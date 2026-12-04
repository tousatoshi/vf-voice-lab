"""
vf_backends - TTS 渲染后端集成包
"""

from .base import TTSBackend
from .voxcpm_adapter import VoxCPMCliAdapter, wsl_to_win_path, split_text_for_voxcpm
from .qwen_adapter import QwenAdapter
from .listen_pack import generate_listen_pack, STANDARD_SCENARIOS

__all__ = [
    "TTSBackend",
    "VoxCPMCliAdapter",
    "wsl_to_win_path",
    "split_text_for_voxcpm",
    "QwenAdapter",
    "generate_listen_pack",
    "STANDARD_SCENARIOS",
]
