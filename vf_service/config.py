"""
vf_service/config.py - VisuForge Voice Fusion Lab 统一动态路径与环境配置层

职责:
1. 基于 REPO_ROOT 动态解析全部工作目录，零个人本机路径硬编码；
2. 加载项目根目录 .env（纯标准库实现，显式环境变量优先）；
3. 统一解析 Qwen3-TTS / ECAPA / WavLM / Faster-Whisper / VoxCPM2 模型与 CLI 路径；
4. 提供 VoxCPM2 可用性检测、ffmpeg 查找与 NVIDIA cuBLAS 动态库预加载辅助。
"""

import ctypes
import importlib.util
import os
import re
import shutil
import site
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional

REPO_ROOT: Path = Path(__file__).resolve().parent.parent


def _expand_env_vars(raw_value: str, parsed_env: Dict[str, str]) -> str:
    """展开 ~ 与 $VAR / ${VAR} 环境变量引用（优先读取 os.environ）"""
    pattern = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")

    def _replace(match: re.Match) -> str:
        var_name = match.group(1) or match.group(2)
        if var_name in os.environ:
            return os.environ[var_name]
        if var_name in parsed_env:
            return parsed_env[var_name]
        if var_name == "HOME":
            return str(Path.home())
        return match.group(0)

    expanded = pattern.sub(_replace, raw_value)
    if expanded.startswith("~"):
        expanded = os.path.expanduser(expanded)
    return expanded


def _load_dotenv(env_file: Path) -> None:
    """读取 .env 文件并注入 os.environ（仅补充未显式设置的变量）"""
    if not env_file.is_file():
        return

    parsed_env: Dict[str, str] = {}
    try:
        content = env_file.read_text(encoding="utf-8")
    except Exception:
        return

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue

        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue

        if (len(val) >= 2) and (
            (val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")
        ):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()

        resolved = _expand_env_vars(val, parsed_env)
        parsed_env[key] = resolved
        if resolved != "":
            os.environ.setdefault(key, resolved)


# 模块导入时加载根目录 .env
_load_dotenv(REPO_ROOT / ".env")

# ---------------------------------------------------------------------------
# 工作区动态数据目录（全部基于 REPO_ROOT 派生）
# ---------------------------------------------------------------------------
REGISTRY_DIR: Path = REPO_ROOT / "registry"
SOURCES_DIR: Path = REPO_ROOT / "vf_sources"
BUILTIN_S0_DIR: Path = SOURCES_DIR / "s0"
UPLOADED_SOURCES_DIR: Path = SOURCES_DIR / "uploaded"
EMBEDDINGS_CACHE_DIR: Path = SOURCES_DIR / "embeddings"
MASTERS_DIR: Path = REPO_ROOT / "masters"
PREVIEWS_DIR: Path = MASTERS_DIR / "previews"
PACKS_DIR: Path = REPO_ROOT / "packs"
CALIBRATIONS_DIR: Path = REPO_ROOT / "calibrations"
RENDERS_DIR: Path = REPO_ROOT / "renders"
TMP_EXCHANGE_DIR: Path = RENDERS_DIR / "tmp_service_exchange"
TEST_DATA_DIR: Path = REPO_ROOT / "test_data"
EVAL_DIR: Path = REPO_ROOT / "eval"

VALIDATOR_MEANS_PATH: Path = EVAL_DIR / "validator_means.pt"
ATTRIBUTE_AXES_PATH: Path = CALIBRATIONS_DIR / "attribute_axes.pt"


def _resolve_path_str(raw_path: str) -> str:
    return _expand_env_vars(raw_path.strip(), {})


def get_models_dir() -> Path:
    """获取模型根目录，默认 $HOME/.cache/vf-voice-lab/models"""
    env_dir = os.environ.get("VF_MODELS_DIR", "").strip()
    if env_dir:
        return Path(_resolve_path_str(env_dir))
    return Path.home() / ".cache" / "vf-voice-lab" / "models"


def _resolve_model_dir(env_keys: Iterable[str], subdir_name: str) -> str:
    for key in env_keys:
        val = os.environ.get(key, "").strip()
        if val:
            return _resolve_path_str(val)

    models_dir = get_models_dir()
    primary = models_dir / subdir_name
    if primary.exists():
        return str(primary)

    # 仅在未显式指定 VF_MODELS_DIR 时检查通用 $HOME/models 回退目录
    if not os.environ.get("VF_MODELS_DIR", "").strip():
        legacy_home = Path.home() / "models" / subdir_name
        if legacy_home.exists():
            return str(legacy_home)

    return str(primary)


def get_qwen_model_path() -> str:
    return _resolve_model_dir(["QWEN_TTS_MODEL_PATH"], "Qwen3-TTS-12Hz-1.7B-Base")


def get_ecapa_model_path() -> str:
    return _resolve_model_dir(["ECAPA_MODEL_PATH"], "spkrec-ecapa-voxceleb")


def get_wavlm_model_path() -> str:
    return _resolve_model_dir(["WAVLM_MODEL_PATH"], "wavlm-base-plus-sv")


def get_whisper_model_path() -> str:
    return _resolve_model_dir(["WHISPER_MODEL_PATH", "VF_WHISPER_PATH"], "faster-whisper-large-v3")


def get_voxcpm2_cli_path() -> str:
    env_val = os.environ.get("VOXCPM2_CLI_PATH", "").strip()
    if env_val:
        return _resolve_path_str(env_val)
    candidate = get_models_dir() / "voxcpm2-cli" / "voxcpm2-cli.exe"
    if candidate.is_file():
        return str(candidate)
    return ""


def get_voxcpm2_base_model_path() -> str:
    env_val = os.environ.get("VOXCPM2_BASE_MODEL_PATH", "").strip()
    if env_val:
        return _resolve_path_str(env_val)
    return str(get_models_dir() / "VoxCPM2" / "VoxCPM2-BaseLM-Q8_0.gguf")


def get_voxcpm2_acoustic_model_path() -> str:
    env_val = os.environ.get("VOXCPM2_ACOUSTIC_MODEL_PATH", "").strip()
    if env_val:
        return _resolve_path_str(env_val)
    return str(get_models_dir() / "VoxCPM2" / "VoxCPM2-Acoustic-F16.gguf")


def is_voxcpm2_available() -> bool:
    """检测可选的 VoxCPM2 CLI 及 GGUF 权重是否已完整配置并存在"""
    cli_path = get_voxcpm2_cli_path()
    base_path = get_voxcpm2_base_model_path()
    acoustic_path = get_voxcpm2_acoustic_model_path()
    return bool(
        cli_path
        and base_path
        and acoustic_path
        and os.path.isfile(cli_path)
        and os.path.isfile(base_path)
        and os.path.isfile(acoustic_path)
    )


def get_ffmpeg_bin() -> Optional[str]:
    """按优先级解析 ffmpeg 可执行文件路径"""
    env_ffmpeg = os.environ.get("VF_FFMPEG_PATH", "").strip()
    if env_ffmpeg:
        resolved = _resolve_path_str(env_ffmpeg)
        if os.path.isfile(resolved):
            return resolved

    cli_path = get_voxcpm2_cli_path()
    if cli_path:
        cli_p = Path(cli_path)
        for cand in [cli_p.parent / "ffmpeg.exe", cli_p.parent.parent / "ffmpeg.exe"]:
            if cand.is_file():
                return str(cand)

    return shutil.which("ffmpeg")


def preload_nvidia_cublas_libs() -> None:
    """动态定位并预加载虚拟环境中的 NVIDIA cuBLAS 动态库（仅 Linux/WSL2 POSIX）"""
    if os.name == "nt":
        return

    search_dirs = []
    for pkg_name in ("nvidia.cublas", "nvidia.cuda_runtime"):
        try:
            spec = importlib.util.find_spec(pkg_name)
            if spec and spec.submodule_search_locations:
                for loc in spec.submodule_search_locations:
                    search_dirs.append(Path(loc) / "lib")
        except Exception:
            pass

    site_roots = []
    try:
        site_roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            site_roots.append(user_site)
    except Exception:
        pass
    site_roots.append(os.path.join(sys.prefix, "lib"))

    for root in site_roots:
        root_p = Path(root)
        search_dirs.append(root_p / "nvidia" / "cublas" / "lib")
        search_dirs.append(root_p / "nvidia" / "cuda_runtime" / "lib")

    seen = set()
    for lib_name in ("libcublasLt.so.12", "libcublas.so.12"):
        for d in search_dirs:
            cand = d / lib_name
            cand_str = str(cand)
            if cand_str in seen or not cand.is_file():
                continue
            seen.add(cand_str)
            try:
                ctypes.CDLL(cand_str)
                break
            except Exception:
                pass


def get_server_host() -> str:
    return os.environ.get("VF_HOST", "0.0.0.0").strip() or "0.0.0.0"


def get_server_port() -> int:
    raw = os.environ.get("VF_PORT", "7860").strip()
    try:
        return int(raw)
    except ValueError:
        return 7860
