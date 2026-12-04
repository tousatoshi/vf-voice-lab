"""
tests/conftest.py - 全局测试配置与隔离清理夹具
在每个测试用例执行前后强制执行 gc.collect() 与 torch.cuda.empty_cache()，防止长测试链路中多实例内存累积撑爆 WSL2。
"""

import gc
import os
import pytest
import torch


@pytest.fixture(autouse=True)
def cleanup_memory_after_each_test():
    """每个测试用例执行前后的内存与显存自清理"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
