"""
tests/test_verifiers_and_score.py - 验证器与评分模块单元测试
"""

import os
import pytest
import numpy as np
import torch

from vf_fusion.score import (
    calculate_cer,
    normalize_and_to_kana,
    calculate_monotonicity,
    calculate_position_error,
    calculate_anti_duplication_margin,
    split_audio_by_silence,
)


@pytest.fixture(autouse=True)
def isolated_env():
    """环境隔离与自动清理"""
    yield
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


def test_calculate_cer_exact_match():
    ref = "あいうえお"
    hyp = "あいうえお"
    cer, ed = calculate_cer(ref, hyp)
    assert cer == 0.0
    assert ed == 0


def test_calculate_cer_mismatch():
    ref = "あいうえお"
    hyp = "あいかえお"
    cer, ed = calculate_cer(ref, hyp)
    assert cer == 0.2  # 1 / 5
    assert ed == 1


def test_normalize_and_to_kana():
    text = "春の穏やかな日差し。"
    kana = normalize_and_to_kana(text)
    assert "。" not in kana
    assert len(kana) > 0


def test_calculate_monotonicity():
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    t_hats = [0.1, 0.3, 0.52, 0.74, 0.95]
    rho = calculate_monotonicity(alphas, t_hats)
    assert pytest.approx(rho, 1e-5) == 1.0

    t_hats_inv = [0.9, 0.7, 0.5, 0.3, 0.1]
    rho_inv = calculate_monotonicity(alphas, t_hats_inv)
    assert pytest.approx(rho_inv, 1e-5) == -1.0


def test_calculate_position_error():
    err = calculate_position_error(0.52, 0.50)
    assert pytest.approx(err, 1e-5) == 0.02


def test_anti_duplication_margin():
    max_c, is_safe = calculate_anti_duplication_margin(0.85, 0.88, tau_dup=0.92)
    assert max_c == 0.88
    assert is_safe is True

    max_c_unsafe, is_safe_unsafe = calculate_anti_duplication_margin(0.85, 0.95, tau_dup=0.92)
    assert max_c_unsafe == 0.95
    assert is_safe_unsafe is False


def test_split_audio_by_silence():
    sr = 16000
    # 构造一段有静音间隔的假音频: 1.5s 信号 + 0.5s 静音 + 1.5s 信号
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
    sig1 = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    silence = np.zeros(int(0.5 * sr), dtype=np.float32)
    sig2 = np.sin(2 * np.pi * 880 * t).astype(np.float32)
    full_audio = np.concatenate([sig1, silence, sig2])

    segs = split_audio_by_silence(full_audio, sr, silence_thresh_db=25.0)
    assert len(segs) >= 2, "Should split into at least 2 segments"
