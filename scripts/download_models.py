"""
scripts/download_models.py - 核心模型幂等自动下载与完整性校验脚本

功能:
1. 读取 vf_service.config 动态模型路径（支持 .env / 环境变量覆盖）
2. 检查本地权重完整性，已完整存在的模型秒级跳过
3. 若未预设 HF_ENDPOINT，自动探测 huggingface.co 连通性，超时/不可达时自动切换 https://hf-mirror.com
4. 通过 huggingface_hub.snapshot_download 支持断点续传下载全部 4 个核心模型
"""

import argparse
import os
import sys
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vf_service.config import (  # noqa: E402
    get_ecapa_model_path,
    get_models_dir,
    get_qwen_model_path,
    get_wavlm_model_path,
    get_whisper_model_path,
)


def _has_large_file(root_dir: Path, suffixes: Tuple[str, ...], min_bytes: int) -> bool:
    if not root_dir.exists():
        return False
    for walk_root, _, files in os.walk(str(root_dir), followlinks=True):
        for fname in files:
            if fname.endswith(suffixes):
                fpath = Path(walk_root) / fname
                try:
                    if fpath.stat().st_size >= min_bytes:
                        return True
                except OSError:
                    pass
    return False


def _is_qwen_complete(model_dir: Path) -> bool:
    return (model_dir / "config.json").is_file() and _has_large_file(
        model_dir, (".safetensors", ".bin"), 10 * 1024 * 1024
    )


def _is_ecapa_complete(model_dir: Path) -> bool:
    ckpt = model_dir / "embedding_model.ckpt"
    norm = model_dir / "mean_var_norm_emb.ckpt"
    classifier = model_dir / "classifier.ckpt"
    encoder_txt = model_dir / "label_encoder.txt"
    return (
        (model_dir / "hyperparams.yaml").is_file()
        and ckpt.is_file()
        and ckpt.stat().st_size >= 1 * 1024 * 1024
        and norm.is_file()
        and norm.stat().st_size > 0
        and classifier.is_file()
        and classifier.stat().st_size >= 1 * 1024 * 1024
        and encoder_txt.is_file()
        and encoder_txt.stat().st_size > 0
    )


def _is_wavlm_complete(model_dir: Path) -> bool:
    return (model_dir / "config.json").is_file() and _has_large_file(
        model_dir, (".bin", ".safetensors"), 10 * 1024 * 1024
    )


def _is_whisper_complete(model_dir: Path) -> bool:
    model_bin = model_dir / "model.bin"
    return (
        (model_dir / "config.json").is_file()
        and model_bin.is_file()
        and model_bin.stat().st_size >= 100 * 1024 * 1024
    )


def _sanitize_socks_proxy_if_unsupported() -> None:
    """若环境设置了 socks5 all_proxy 但未安装 PySocks/socksio 且已有 HTTP 代理，则清理以免 requests 崩溃"""
    for key in ("all_proxy", "ALL_PROXY"):
        val = os.environ.get(key, "").strip().lower()
        if val.startswith("socks"):
            has_http = any(os.environ.get(k, "").strip() for k in ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY"))
            if has_http:
                os.environ.pop(key, None)


def configure_hf_endpoint(timeout_s: float = 5.0) -> str:
    """探测 HuggingFace 连通性，未设置 HF_ENDPOINT 且官方源不可达时自动切换至 hf-mirror.com"""
    _sanitize_socks_proxy_if_unsupported()
    preset = os.environ.get("HF_ENDPOINT", "").strip()
    if preset:
        print(f"[ModelDownloader] 使用预设镜像/端点 HF_ENDPOINT={preset}")
        return preset

    active_proxy = (
        os.environ.get("https_proxy")
        or os.environ.get("HTTPS_PROXY")
        or os.environ.get("http_proxy")
        or os.environ.get("HTTP_PROXY")
        or ""
    ).strip()
    if active_proxy:
        print(f"[ModelDownloader] 检测到当前网络代理: {active_proxy}")

    probe_url = "https://huggingface.co"
    try:
        req = urllib.request.Request(probe_url, method="HEAD", headers={"User-Agent": "vf-voice-lab/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status < 400:
                print("[ModelDownloader] 🌐 已连通官方源 https://huggingface.co")
                return probe_url
    except Exception as exc:
        print(f"[ModelDownloader] ⚠️ 访问 huggingface.co 超时或受限 ({exc})，自动切换镜像源 https://hf-mirror.com")

    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    return "https://hf-mirror.com"


def get_model_specs() -> List[Dict[str, object]]:
    return [
        {
            "name": "Qwen3-TTS-12Hz-1.7B-Base (核心融合引擎)",
            "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            "local_dir": Path(get_qwen_model_path()),
            "validator": _is_qwen_complete,
        },
        {
            "name": "ECAPA-VoxCeleb (主说话人验证器)",
            "repo_id": "speechbrain/spkrec-ecapa-voxceleb",
            "local_dir": Path(get_ecapa_model_path()),
            "validator": _is_ecapa_complete,
        },
        {
            "name": "WavLM-Base-Plus-SV (辅说话人验证器)",
            "repo_id": "microsoft/wavlm-base-plus-sv",
            "local_dir": Path(get_wavlm_model_path()),
            "validator": _is_wavlm_complete,
        },
        {
            "name": "Faster-Whisper-Large-v3 (ASR CER 质检)",
            "repo_id": "Systran/faster-whisper-large-v3",
            "local_dir": Path(get_whisper_model_path()),
            "validator": _is_whisper_complete,
        },
    ]


def ensure_models(check_only: bool = False, probe_network: bool = False) -> int:
    models_root = get_models_dir()
    print(f"[ModelDownloader] 模型根目录: {models_root}")
    specs = get_model_specs()

    missing_specs = []
    for spec in specs:
        name = str(spec["name"])
        local_dir: Path = spec["local_dir"]  # type: ignore[assignment]
        validator: Callable[[Path], bool] = spec["validator"]  # type: ignore[assignment]
        if validator(local_dir):
            print(f"[ModelDownloader] ✅ {name} 已就绪（跳过下载）: {local_dir}")
        else:
            print(f"[ModelDownloader] ⏳ {name} 待下载/补全: {local_dir}")
            missing_specs.append(spec)

    if not missing_specs:
        if probe_network:
            configure_hf_endpoint()
        print("[ModelDownloader] 🎉 全部 4 个核心模型校验通过！")
        return 0

    if check_only:
        if probe_network:
            configure_hf_endpoint()
        print(f"[ModelDownloader] ❌ 检测到 {len(missing_specs)} 个模型缺失或不完整（check-only 模式退出）")
        return 1

    # 必须在导入 huggingface_hub 前完成 HF_ENDPOINT 配置
    configure_hf_endpoint()
    from huggingface_hub import snapshot_download

    models_root.mkdir(parents=True, exist_ok=True)
    for idx, spec in enumerate(missing_specs, start=1):
        name = str(spec["name"])
        repo_id = str(spec["repo_id"])
        local_dir = spec["local_dir"]  # type: ignore[assignment]
        validator = spec["validator"]  # type: ignore[assignment]

        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"[ModelDownloader] ⬇️ ({idx}/{len(missing_specs)}) 正在下载 {repo_id} -> {local_dir} ...")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            max_workers=4,
        )
        if not validator(local_dir):
            raise RuntimeError(f"模型下载后完整性校验失败: {repo_id} ({local_dir})")
        print(f"[ModelDownloader] ✅ {name} 下载并校验完成！")

    print("[ModelDownloader] 🎉 全部核心模型准备完毕！")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="VisuForge Voice Fusion Lab 模型自动下载与校验工具")
    parser.add_argument("--check-only", action="store_true", help="仅检查模型完整性，不执行下载")
    parser.add_argument("--probe-network", action="store_true", help="强制执行一次 HuggingFace 连通性探测")
    parser.add_argument("--models-dir", default="", help="临时覆盖 VF_MODELS_DIR")
    args = parser.parse_args()

    if args.models_dir:
        os.environ["VF_MODELS_DIR"] = os.path.abspath(os.path.expanduser(args.models_dir))

    return ensure_models(check_only=args.check_only, probe_network=args.probe_network)


if __name__ == "__main__":
    sys.exit(main())
