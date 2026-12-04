"""
tests/test_calibrate.py - 闭环校准与多源占比控制单元测试
"""

import pytest
import numpy as np
import torch
from vf_fusion.calibrate import VoiceCalibrator


@pytest.fixture(autouse=True)
def isolated_env():
    """环境隔离与自动清理"""
    yield
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


def test_normalize_position():
    # t0 = 0.3, t1 = 0.7 -> span = 0.4
    t_hat = 0.5
    t_tilde = VoiceCalibrator.normalize_position(t_hat, t0=0.3, t1=0.7)
    assert pytest.approx(t_tilde, 1e-5) == 0.5

    # 边界保护
    assert VoiceCalibrator.normalize_position(0.1, t0=0.3, t1=0.7) == 0.0
    assert VoiceCalibrator.normalize_position(0.9, t0=0.3, t1=0.7) == 1.0


def test_fit_isotonic_curve_and_inversion():
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    t_tildes = [0.0, 0.18, 0.48, 0.72, 1.0]

    iso, grid, rho = VoiceCalibrator.fit_isotonic_curve(alphas, t_tildes)
    assert rho >= 0.99
    assert len(grid) == 21

    # 测试目标反查
    alpha_mid = VoiceCalibrator.alpha_for_position(grid, 0.48)
    assert pytest.approx(alpha_mid, 0.05) == 0.5

    alpha_0 = VoiceCalibrator.alpha_for_position(grid, 0.0)
    assert alpha_0 == 0.0

    alpha_1 = VoiceCalibrator.alpha_for_position(grid, 1.0)
    assert alpha_1 == 1.0


def test_multi_source_weight_update_three_sources():
    # 3 声源: 目标占比 [0.4, 0.3, 0.3]
    # 当前测量 [0.5, 0.25, 0.25] (A 偏大，B/C 偏小)
    curr_w = [0.3333, 0.3333, 0.3334]
    meas_shares = [0.5, 0.25, 0.25]
    targ_shares = [0.4, 0.3, 0.3]

    new_w = VoiceCalibrator.multi_source_weight_update(curr_w, meas_shares, targ_shares, eta=0.5)
    assert len(new_w) == 3
    assert pytest.approx(sum(new_w), 1e-3) == 1.0
    # A 的权重应当减少，B/C 的权重应当增加
    assert new_w[0] < curr_w[0]
    assert new_w[1] > curr_w[1]
    assert new_w[2] > curr_w[2]
