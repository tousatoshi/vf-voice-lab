"""
vf_service - VisuForge Voice Fusion Lab 服务化与全功能工作台
"""

from .gpu_lock import gpu_lock, get_gpu_lock

__all__ = ["gpu_lock", "get_gpu_lock"]
