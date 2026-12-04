#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# VisuForge Voice Fusion Lab (vf-voice-lab) 一键环境部署与工作台启动脚本
# ==============================================================================

# ------------------------------------------------------------------------------
# Step 1: 动态定位项目根目录并加载 .env 中的基础配置（不覆盖显式环境变量）
# ------------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 若用户在 Windows 下直接双击运行（Git Bash / MSYS2 / Cygwin），自动桥接至 WSL2 执行
case "$(uname -s 2>/dev/null || true)" in
  MINGW*|MSYS*|CYGWIN*)
    echo "[Setup] 检测到 Windows Git Bash / MSYS 环境，正在自动切换至 WSL2 执行..."
    if ! command -v wsl.exe >/dev/null 2>&1; then
      echo "❌ 未检测到 WSL2 (wsl.exe)！请先在管理员 PowerShell 中运行："
      echo "   wsl --install -d Ubuntu"
      if [ "${VF_NO_PAUSE:-0}" != "1" ] && [ -t 0 ]; then
        read -r -p "按回车键关闭窗口..." _ || true
      fi
      exit 1
    fi

    WSL_ARGS=()
    if ! MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" wsl.exe -e bash -c "exit 0" >/dev/null 2>&1; then
      for cand_distro in Ubuntu Ubuntu-24.04 Ubuntu-22.04 Ubuntu-20.04 Debian; do
        if MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" wsl.exe -d "$cand_distro" -e bash -c "exit 0" >/dev/null 2>&1; then
          WSL_ARGS=(-d "$cand_distro")
          break
        fi
      done
      if [ "${#WSL_ARGS[@]}" -eq 0 ]; then
        echo "❌ 检测到 WSL2，但未找到已初始化的 Ubuntu / Linux 发行版。"
        echo "   请先在 PowerShell 执行: wsl --install -d Ubuntu"
        if [ "${VF_NO_PAUSE:-0}" != "1" ] && [ -t 0 ]; then
          read -r -p "按回车键关闭窗口..." _ || true
        fi
        exit 1
      fi
    fi

    WIN_SCRIPT_DIR="$(cygpath -w "$SCRIPT_DIR" 2>/dev/null || pwd -W 2>/dev/null || echo "$SCRIPT_DIR")"
    export VF_WIN_HTTP_PROXY="${VF_WIN_HTTP_PROXY:-${http_proxy:-${HTTP_PROXY:-}}}"
    export VF_WIN_HTTPS_PROXY="${VF_WIN_HTTPS_PROXY:-${https_proxy:-${HTTPS_PROXY:-}}}"
    if [ -n "${WSLENV:-}" ]; then
      export WSLENV="${WSLENV}:VF_WIN_HTTP_PROXY/u:VF_WIN_HTTPS_PROXY/u"
    else
      export WSLENV="VF_WIN_HTTP_PROXY/u:VF_WIN_HTTPS_PROXY/u"
    fi
    set +e
    MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*" wsl.exe "${WSL_ARGS[@]}" --cd "$WIN_SCRIPT_DIR" bash ./setup_and_run.sh "$@"
    WSL_EXIT=$?
    set -e
    if [ "$WSL_EXIT" -ne 0 ]; then
      echo ""
      echo "❌ WSL2 执行失败 (退出码: $WSL_EXIT)。"
      if [ "${VF_NO_PAUSE:-0}" != "1" ] && [ -t 0 ]; then
        read -r -p "按回车键关闭窗口..." _ || true
      fi
    fi
    exit "$WSL_EXIT"
    ;;
esac

load_env_defaults() {
  local env_file="$SCRIPT_DIR/.env"
  [ -f "$env_file" ] || return 0
  while IFS= read -r raw_line || [ -n "$raw_line" ]; do
    raw_line="${raw_line%$'\r'}"
    local line="${raw_line#"${raw_line%%[![:space:]]*}"}"
    [ -z "$line" ] && continue
    [[ "$line" == \#* ]] && continue
    [[ "$line" == export\ * ]] && line="${line#export }"
    [[ "$line" != *=* ]] && continue

    local key="${line%%=*}"
    local val="${line#*=}"
    key="${key%"${key##*[![:space:]]}"}"
    val="${val#"${val%%[![:space:]]*}"}"
    val="${val%"${val##*[![:space:]]}"}"

    if [[ "$val" =~ ^\"(.*)\"$ ]]; then
      val="${BASH_REMATCH[1]}"
    elif [[ "$val" =~ ^\'(.*)\'$ ]]; then
      val="${BASH_REMATCH[1]}"
    fi

    val="${val//\$HOME/$HOME}"
    val="${val//\$\{HOME\}/$HOME}"
    if [[ "$val" == "~/"* ]]; then
      val="$HOME/${val#~/}"
    fi

    case "$key" in
      VF_VENV_DIR|VF_MODELS_DIR|VF_PORT|VF_HOST|HF_ENDPOINT|VF_SKIP_DOWNLOAD|VF_NO_BROWSER|http_proxy|https_proxy|HTTP_PROXY|HTTPS_PROXY|no_proxy|NO_PROXY)
        if [ -z "${!key:-}" ] && [ -n "$val" ]; then
          export "$key=$val"
        fi
        ;;
    esac
  done < "$env_file"
}

load_env_defaults

_tcp_reachable() {
  local host="$1"
  local port="$2"
  timeout 1 bash -c "exec 3<>/dev/tcp/${host}/${port}" >/dev/null 2>&1
}

configure_wsl_proxy() {
  local base_no_proxy="${NO_PROXY:-${no_proxy:-}}"
  for lo in 127.0.0.1 localhost ::1; do
    if [[ ",${base_no_proxy}," != *",${lo},"* ]]; then
      base_no_proxy="${base_no_proxy:+${base_no_proxy},}${lo}"
    fi
  done
  export NO_PROXY="$base_no_proxy"
  export no_proxy="$base_no_proxy"

  local raw_proxy="${https_proxy:-${HTTPS_PROXY:-${http_proxy:-${HTTP_PROXY:-${VF_WIN_HTTPS_PROXY:-${VF_WIN_HTTP_PROXY:-}}}}}}"
  if [ -z "$raw_proxy" ]; then
    # 清理不可用的 socks all_proxy，避免无 PySocks 时 Python requests 报错
    local raw_all="${all_proxy:-${ALL_PROXY:-}}"
    if [[ "$raw_all" == socks* ]]; then
      unset all_proxy ALL_PROXY
    fi
    return 0
  fi

  local clean="${raw_proxy#*://}"
  clean="${clean%%/*}"
  clean="${clean##*@}"
  local host="${clean%%:*}"
  local port="${clean##*:}"
  if [ -z "$host" ] || [ -z "$port" ] || [ "$host" = "$port" ] || ! [[ "$port" =~ ^[0-9]+$ ]]; then
    return 0
  fi

  local resolved_url=""
  if [ "$host" = "127.0.0.1" ] || [ "$host" = "localhost" ]; then
    if _tcp_reachable "127.0.0.1" "$port"; then
      resolved_url="http://127.0.0.1:${port}"
      echo "[Net] 🌐 已接通宿主机代理: $resolved_url"
    else
      local win_ip=""
      if command -v ip >/dev/null 2>&1; then
        win_ip="$(ip route show default 2>/dev/null | awk '/default/ {print $3; exit}' || true)"
      fi
      if [ -z "$win_ip" ] && [ -r /etc/resolv.conf ]; then
        win_ip="$(awk '/^nameserver / {print $2; exit}' /etc/resolv.conf 2>/dev/null || true)"
      fi
      if [ -n "$win_ip" ] && _tcp_reachable "$win_ip" "$port"; then
        resolved_url="http://${win_ip}:${port}"
        echo "[Net] 🌐 检测到 WSL2 NAT 模式，已自动映射宿主机代理: $resolved_url"
      else
        unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
        echo "[Net] ⚠️ 检测到 Windows 代理 127.0.0.1:${port} 在 WSL2 NAT 模式下不可达；"
        echo "      如需让 WSL2 走代理请在代理客户端开启「允许局域网连接」或在 %UserProfile%\\.wslconfig 开启 mirrored 模式，当前已回退直连/镜像源。"
        return 0
      fi
    fi
  else
    if _tcp_reachable "$host" "$port"; then
      resolved_url="http://${host}:${port}"
      echo "[Net] 🌐 已接通网络代理: $resolved_url"
    else
      unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
      echo "[Net] ⚠️ 配置的代理 ${host}:${port} 不可达，已清理代理变量并回退直连/镜像源。"
      return 0
    fi
  fi

  export http_proxy="$resolved_url"
  export https_proxy="$resolved_url"
  export HTTP_PROXY="$resolved_url"
  export HTTPS_PROXY="$resolved_url"
  # 清理未安装 PySocks 时导致 requests/httpx 报错的 socks5 all_proxy
  if [[ "${all_proxy:-${ALL_PROXY:-}}" == socks* ]]; then
    unset all_proxy ALL_PROXY
  fi
}

configure_wsl_proxy

SETUP_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --setup-only) SETUP_ONLY=1 ;;
  esac
done

echo "=================================================="
echo " VisuForge Voice Fusion Lab — 一键环境配置与启动"
echo " 项目目录: $SCRIPT_DIR"
echo "=================================================="

# ------------------------------------------------------------------------------
# Step 2: 在 WSL2 / Linux 原生 ext4 目录自动创建 Python 虚拟环境
# ------------------------------------------------------------------------------
VENV_DIR="${VF_VENV_DIR:-$HOME/.venvs/vf-voice-lab}"

find_uv() {
  if command -v uv >/dev/null 2>&1; then
    command -v uv
    return 0
  fi
  for cand in "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
    if [ -x "$cand" ]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

UV_BIN="$(find_uv || true)"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[Setup] 正在创建原生虚拟环境: $VENV_DIR ..."
  mkdir -p "$(dirname "$VENV_DIR")"

  if ! command -v python3 >/dev/null 2>&1; then
    echo "❌ 未检测到 python3！请先安装 Python >= 3.10（推荐 Ubuntu: sudo apt-get update && sudo apt-get install -y python3 python3-venv）。"
    exit 1
  fi

  PY_OK="$(python3 -c 'import sys; print(1 if sys.version_info >= (3, 10) else 0)')"
  if [ "$PY_OK" != "1" ]; then
    PY_VER="$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
    echo "❌ 当前 python3 版本为 $PY_VER，要求 >= 3.10。"
    exit 1
  fi

  if [ -n "$UV_BIN" ]; then
    "$UV_BIN" venv --python 3.12 --seed "$VENV_DIR" || "$UV_BIN" venv --seed "$VENV_DIR"
  else
    if ! python3 -m venv "$VENV_DIR" 2>/dev/null; then
      rm -rf "$VENV_DIR"
      echo "[Setup] 系统 python3 -m venv 不可用（缺少 python3-venv），正在尝试自动安装 uv..."
      if command -v curl >/dev/null 2>&1; then
        curl -LsSf --max-time 30 https://astral.sh/uv/install.sh | sh || true
        UV_BIN="$(find_uv || true)"
      fi
      if [ -n "$UV_BIN" ]; then
        "$UV_BIN" venv --python 3.12 --seed "$VENV_DIR" || "$UV_BIN" venv --seed "$VENV_DIR"
      else
        echo "❌ 虚拟环境创建失败！请在终端执行以下指令后重试："
        echo "   sudo apt-get update && sudo apt-get install -y python3-venv python3-pip"
        exit 1
      fi
    fi
  fi
else
  echo "[Setup] ✅ 虚拟环境已存在: $VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"

# 确保包安装器可用（uv pip 或 python -m pip）
if [ -z "$UV_BIN" ] && ! "$VENV_PY" -m pip --version >/dev/null 2>&1; then
  echo "[Setup] 当前虚拟环境缺少 pip，正在尝试自动补齐..."
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf --max-time 30 https://astral.sh/uv/install.sh | sh || true
    UV_BIN="$(find_uv || true)"
  fi
fi

export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-60}"
export UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-3}"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-4}"

pip_install() {
  local attempt
  for attempt in 1 2; do
    if [ -n "$UV_BIN" ]; then
      if "$UV_BIN" pip install --python "$VENV_PY" "$@"; then
        return 0
      fi
    else
      if "$VENV_PY" -m pip install --retries 3 --timeout 60 "$@"; then
        return 0
      fi
    fi
    if [ "$attempt" -lt 2 ]; then
      echo "[Setup] ⚠️ 网络下载波动，2 秒后重试（第 $((attempt + 1))/2 次）..."
      sleep 2
    fi
  done
  return 1
}

detect_fast_mirror() {
  # Respect explicit user index overrides
  if [ -n "${PIP_INDEX_URL:-}" ] || [ -n "${UV_INDEX_URL:-}" ]; then
    echo "0"
    return 0
  fi
  if ! command -v curl >/dev/null 2>&1; then
    echo "0"
    return 0
  fi
  local bytes
  bytes="$(curl -sSL -r 0-2097151 --max-time 3 -o /dev/null -w '%{size_download}' \
    'https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp312-cp312-linux_x86_64.whl' 2>/dev/null || true)"
  bytes="${bytes%%.*}"
  if [ "${bytes:-0}" -ge 524288 ] 2>/dev/null; then
    echo "0"
    return 0
  fi
  local code
  code="$(curl -sS --max-time 3 -o /dev/null -w '%{http_code}' 'https://mirrors.aliyun.com/pypi/simple/torch/' 2>/dev/null || true)"
  if [ "$code" = "200" ]; then
    echo "1"
  else
    echo "0"
  fi
}

# ------------------------------------------------------------------------------
# Step 3: 智能安装 CUDA PyTorch 与项目依赖（二次启动秒级跳过）
# ------------------------------------------------------------------------------
REQ_FILE="$SCRIPT_DIR/requirements.txt"
REQ_HASH="$(sha256sum "$REQ_FILE" | awk '{print $1}')"
STAMP_FILE="$VENV_DIR/.vf_deps.sha256"

deps_ready() {
  [ -f "$STAMP_FILE" ] || return 1
  local recorded
  recorded="$(cat "$STAMP_FILE" 2>/dev/null || true)"
  [ "$recorded" = "$REQ_HASH" ] || return 1
  "$VENV_PY" -c "import torch, torchaudio, gradio, fastapi, uvicorn, qwen_tts, faster_whisper, speechbrain, transformers, huggingface_hub, parselmouth, pykakasi, soundfile, librosa, sklearn, scipy, numpy, pytest, httpx" >/dev/null 2>&1
}

if deps_ready; then
  echo "[Setup] ✅ Python 依赖校验通过（跳过安装）"
else
  echo "[Setup] 正在检测 GPU 与安装依赖..."
  if [ -z "$UV_BIN" ]; then
    "$VENV_PY" -m pip install --upgrade pip
  fi

  HAS_GPU=0
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    HAS_GPU=1
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo 'NVIDIA GPU')"
    echo "[Setup] 🎮 检测到 NVIDIA GPU: $GPU_NAME"
  else
    echo "[Setup] ⚠️ 未检测到可用 NVIDIA GPU，将安装 CPU 版 PyTorch"
  fi

  NEED_TORCH=1
  if [ "$HAS_GPU" -eq 1 ]; then
    if "$VENV_PY" -c "import torch, torchaudio; assert torch.cuda.is_available()" >/dev/null 2>&1; then
      NEED_TORCH=0
    fi
  else
    if "$VENV_PY" -c "import torch, torchaudio" >/dev/null 2>&1; then
      NEED_TORCH=0
    fi
  fi

  USE_CN_MIRROR="$(detect_fast_mirror)"
  if [ "$USE_CN_MIRROR" = "1" ]; then
    echo "[Setup] 🌐 检测到 PyTorch 官方源较慢，自动优先使用阿里云 PyPI 镜像 (mirrors.aliyun.com)"
  fi

  if [ "$NEED_TORCH" -eq 1 ]; then
    if [ "$HAS_GPU" -eq 1 ]; then
      echo "[Setup] ⬇️ 正在安装 PyTorch 2.6.0 (CUDA 12.4)..."
      if [ "$USE_CN_MIRROR" = "1" ]; then
        if ! pip_install torch==2.6.0 torchaudio==2.6.0 --index-url https://mirrors.aliyun.com/pypi/simple; then
          echo "[Setup] ⚠️ 阿里云镜像下载失败，回退至 PyTorch 官方源..."
          pip_install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
        fi
      else
        if ! pip_install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124; then
          echo "[Setup] ⚠️ PyTorch 官方源下载失败，自动切换至阿里云 PyPI 镜像重试..."
          pip_install torch==2.6.0 torchaudio==2.6.0 --index-url https://mirrors.aliyun.com/pypi/simple
        fi
      fi
    else
      echo "[Setup] ⬇️ 正在安装 PyTorch 2.6.0 (CPU)..."
      pip_install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
    fi
  else
    echo "[Setup] ✅ PyTorch 已满足环境要求"
  fi

  TORCH_CONSTRAINT="$VENV_DIR/.vf_torch_constraints.txt"
  printf 'torch==2.6.0\ntorchaudio==2.6.0\n' > "$TORCH_CONSTRAINT"

  echo "[Setup] ⬇️ 正在安装 requirements.txt..."
  if [ "$USE_CN_MIRROR" = "1" ]; then
    if ! pip_install -c "$TORCH_CONSTRAINT" -r "$REQ_FILE" --index-url https://mirrors.aliyun.com/pypi/simple; then
      echo "[Setup] ⚠️ 阿里云镜像安装失败，回退至默认 PyPI 源..."
      pip_install -c "$TORCH_CONSTRAINT" -r "$REQ_FILE"
    fi
  else
    if ! pip_install -c "$TORCH_CONSTRAINT" -r "$REQ_FILE"; then
      echo "[Setup] ⚠️ 默认 PyPI 源下载失败，自动切换至阿里云镜像重试..."
      pip_install -c "$TORCH_CONSTRAINT" -r "$REQ_FILE" --index-url https://mirrors.aliyun.com/pypi/simple
    fi
  fi
  rm -f "$TORCH_CONSTRAINT"
  echo "$REQ_HASH" > "$STAMP_FILE"
  echo "[Setup] ✅ 依赖安装完成"
fi

# ------------------------------------------------------------------------------
# Step 4: 自动生成 .env 并下载/校验核心模型
# ------------------------------------------------------------------------------
DEFAULT_MODELS_DIR="${VF_MODELS_DIR:-$HOME/.cache/vf-voice-lab/models}"
if [ ! -f "$SCRIPT_DIR/.env" ] && [ -f "$SCRIPT_DIR/.env.example" ]; then
  echo "[Setup] 📝 未检测到 .env，正在从 .env.example 自动生成默认配置..."
  cp "$SCRIPT_DIR/.env.example" "$SCRIPT_DIR/.env"
  "$VENV_PY" -c '
import pathlib, sys
p = pathlib.Path(sys.argv[1])
models_dir = sys.argv[2]
txt = p.read_text(encoding="utf-8")
txt = txt.replace("VF_MODELS_DIR=$HOME/.cache/vf-voice-lab/models", f"VF_MODELS_DIR={models_dir}")
p.write_text(txt, encoding="utf-8")
' "$SCRIPT_DIR/.env" "$DEFAULT_MODELS_DIR"
  echo "[Setup] ✅ 已生成 .env (VF_MODELS_DIR=$DEFAULT_MODELS_DIR)"
fi

if [ "${VF_SKIP_DOWNLOAD:-0}" != "1" ]; then
  echo "[Setup] 🔍 正在校验并自动下载核心模型（若已存在将自动跳过）..."
  "$VENV_PY" "$SCRIPT_DIR/scripts/download_models.py"
fi

if [ "$SETUP_ONLY" -eq 1 ]; then
  echo "[Setup] 🎉 --setup-only 模式执行完毕，环境与模型已就绪。"
  exit 0
fi

# ------------------------------------------------------------------------------
# Step 5: 端口检测、后台自动打开浏览器并启动服务
# ------------------------------------------------------------------------------
PORT="${VF_PORT:-7860}"
PORT_BUSY="$("$VENV_PY" -c "
import socket, sys
port = int(sys.argv[1])
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    busy = (s.connect_ex(('127.0.0.1', port)) == 0)
finally:
    s.close()
print(1 if busy else 0)
" "$PORT")"

if [ "$PORT_BUSY" = "1" ]; then
  echo "❌ 端口 $PORT 已被其他进程占用！"
  echo "   请先关闭占用该端口的服务，或使用新端口启动: VF_PORT=7861 ./setup_and_run.sh"
  exit 1
fi

BROWSER_PID=""
cleanup_watcher() {
  if [ -n "$BROWSER_PID" ]; then
    kill "$BROWSER_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup_watcher EXIT INT TERM

if [ "${VF_NO_BROWSER:-0}" != "1" ]; then
  (
    for _ in $(seq 1 120); do
      if "$VENV_PY" -c "
import sys, urllib.request
url = f'http://127.0.0.1:{sys.argv[1]}/v1/sources'
try:
    with urllib.request.urlopen(url, timeout=1.5) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
" "$PORT" >/dev/null 2>&1; then
        URL="http://127.0.0.1:${PORT}"
        if grep -qiE "microsoft|wsl" /proc/version 2>/dev/null && command -v cmd.exe >/dev/null 2>&1; then
          cmd.exe /c start "" "$URL" >/dev/null 2>&1 || true
        elif command -v xdg-open >/dev/null 2>&1; then
          xdg-open "$URL" >/dev/null 2>&1 || true
        fi
        exit 0
      fi
      sleep 1
    done
  ) &
  BROWSER_PID=$!
fi

echo "[Launch] 🚀 正在启动 VisuForge Voice Fusion Lab 服务 (http://127.0.0.1:${PORT})..."
if "$VENV_PY" -m vf_service.run; then
  echo "✅ VisuForge Voice Fusion Lab 已安全停止。"
  exit 0
else
  EXIT_CODE=$?
  exit "$EXIT_CODE"
fi

