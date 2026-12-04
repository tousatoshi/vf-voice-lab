"""
vf_service/gpu_lock.py - 全局单 GPU 显存串行互斥锁
确保 Qwen3-TTS 融合引擎与 VoxCPM2 CLI 在 8GB 显存下单任务严格串行执行，杜绝显存争抢导致 OOM。
"""

import sys
import threading
from contextlib import contextmanager
from typing import Generator


class _GPUSerialLock:
    def __init__(self):
        self._lock = threading.Lock()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        return self._lock.acquire(blocking=blocking, timeout=timeout)

    def release(self) -> None:
        try:
            self._empty_cuda_cache()
        finally:
            self._lock.release()

    def _empty_cuda_cache(self) -> None:
        if "torch" in sys.modules:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    @contextmanager
    def hold(self) -> Generator[None, None, None]:
        self.acquire()
        try:
            self._empty_cuda_cache()
            yield
        finally:
            self.release()


_GLOBAL_GPU_LOCK = _GPUSerialLock()


def get_gpu_lock() -> _GPUSerialLock:
    """获取单例 GPU 串行锁"""
    return _GLOBAL_GPU_LOCK


gpu_lock = _GLOBAL_GPU_LOCK.hold
