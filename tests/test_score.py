"""
tests/test_score.py - 全维度候选评分器与参考质检门单元测试
"""

import pytest
import numpy as np
import torch
from vf_fusion.score import (
    calculate_mos_proxy,
    check_reference_audio_quality,
)


@pytest.fixture(autouse=True)
def isolated_env():
    """环境隔离与自动清理"""
    yield
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


def test_mos_proxy_normal_audio():
    sr = 24000
    t = np.linspace(0, 0.4, int(0.4 * sr), endpoint=False)
    # 模拟真实语音的语音段 + 停顿段结构
    burst = (0.5 * np.sin(2 * np.pi * 300 * t) + 0.2 * np.sin(2 * np.pi * 600 * t)).astype(np.float32)
    silence = np.zeros(int(0.1 * sr), dtype=np.float32)
    wav = np.concatenate([burst, silence, burst, silence])
    mos = calculate_mos_proxy(wav, sr=sr)
    assert 1.0 <= mos <= 5.0
    assert mos >= 2.5, f"Clean audio should get reasonable MOS, got {mos}"


def test_mos_proxy_empty_or_silence():
    sr = 24000
    silent = np.zeros(sr, dtype=np.float32)
    mos = calculate_mos_proxy(silent, sr=sr)
    assert mos == 1.0


def test_reference_audio_quality_pass():
    sr = 16000
    t = np.linspace(0, 0.8, int(0.8 * sr), endpoint=False)
    # 正常语音模拟: 语音段 + 停顿段 (高动态范围, 适度音量)
    burst = (0.5 * np.sin(2 * np.pi * 250 * t)).astype(np.float32)
    silence = np.zeros(int(0.2 * sr), dtype=np.float32)
    clean_wav = np.concatenate([burst, silence, burst, silence])
    res = check_reference_audio_quality(clean_wav, sr=sr)
    assert res["passed"] is True
    assert res["reason"] == "PASS"


def test_reference_audio_quality_rejection_low_snr():
    sr = 16000
    # 纯强白噪声 (SNR 极低)
    noise = np.random.randn(sr * 2).astype(np.float32) * 0.1
    res = check_reference_audio_quality(noise, sr=sr, min_snr_db=15.0)
    assert res["passed"] is False
    assert "SNR" in res["reason"]


def test_reference_audio_quality_rejection_clipping():
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # 大量削波爆音 (clip at 1.0)
    loud_wav = np.clip(5.0 * np.sin(2 * np.pi * 200 * t), -1.0, 1.0).astype(np.float32)
    res = check_reference_audio_quality(loud_wav, sr=sr, max_clipping_ratio=0.01)
    assert res["passed"] is False
    assert "削波爆音" in res["reason"]
