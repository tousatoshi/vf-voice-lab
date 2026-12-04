"""
tests/test_dsp.py - Praat 确定性声学变换单元测试
"""

import pytest
import numpy as np
import torch
from vf_fusion.dsp import change_gender, MIN_FORMANT_SHIFT, MAX_FORMANT_SHIFT, MIN_SEMITONE_SHIFT, MAX_SEMITONE_SHIFT


@pytest.fixture(autouse=True)
def isolated_env():
    """环境隔离与自动清理"""
    yield
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


def generate_synthetic_voiced_sound(sr=16000, duration_s=1.0, f0=200.0):
    """构造合成有声信号"""
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    # 基波 + 谐波构造
    wav = 0.6 * np.sin(2 * np.pi * f0 * t) + 0.3 * np.sin(2 * np.pi * 2 * f0 * t) + 0.1 * np.sin(2 * np.pi * 3 * f0 * t)
    return wav.astype(np.float32)


def test_dsp_semitone_shift():
    sr = 16000
    wav = generate_synthetic_voiced_sound(sr=sr, duration_s=1.0, f0=200.0)

    # 向上移动 2 半音
    out_wav, out_sr, meta = change_gender(wav, sr=sr, semitones=2.0)
    assert out_sr == sr
    assert len(out_wav) > 0
    assert meta["semitones"] == 2.0
    expected_f0 = 200.0 * (2.0 ** (2.0 / 12.0))
    assert pytest.approx(meta["new_pitch_median"], rel=0.05) == expected_f0


def test_dsp_formant_shift():
    sr = 16000
    wav = generate_synthetic_voiced_sound(sr=sr, duration_s=1.0, f0=220.0)

    # 共振峰上移 4% (在新的 0.94~1.06 护栏内)
    out_wav, out_sr, meta = change_gender(wav, sr=sr, formant_shift_ratio=1.04)
    assert out_sr == sr
    assert meta["formant_shift_ratio"] == 1.04


def test_dsp_guardrails_clamping():
    sr = 16000
    wav = generate_synthetic_voiced_sound(sr=sr, duration_s=0.5, f0=200.0)

    # 超限参数应被自动裁剪至护栏内
    out_wav, out_sr, meta = change_gender(wav, sr=sr, formant_shift_ratio=1.5, semitones=10.0)
    assert meta["formant_shift_ratio"] == MAX_FORMANT_SHIFT
    assert meta["semitones"] == MAX_SEMITONE_SHIFT
