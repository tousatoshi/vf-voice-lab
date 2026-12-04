"""
tests/test_fuse.py - 核心融合算子单元测试
"""

import math
import pytest
import torch

from vf_fusion.fuse import lerp, slerp, fuse_pair, fuse_embeddings


@pytest.fixture(autouse=True)
def isolated_env(tmp_path):
    """环境隔离与 Teardown fixture"""
    # 测试仅在内存/临时空间中进行
    yield
    # teardown: 确保无任何临时数据残留
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


def test_lerp_endpoints():
    v0 = torch.tensor([1.0, 2.0, 3.0])
    v1 = torch.tensor([4.0, 5.0, 6.0])

    res0 = lerp(v0, v1, 0.0)
    assert torch.allclose(res0, v0), "lerp(alpha=0) must equal v0"

    res1 = lerp(v0, v1, 1.0)
    assert torch.allclose(res1, v1), "lerp(alpha=1) must equal v1"

    res_mid = lerp(v0, v1, 0.5)
    expected = torch.tensor([2.5, 3.5, 4.5])
    assert torch.allclose(res_mid, expected), "lerp(alpha=0.5) incorrect"


def test_slerp_orthogonal_and_endpoints():
    # 两个正交单位向量
    v0 = torch.tensor([1.0, 0.0, 0.0])
    v1 = torch.tensor([0.0, 1.0, 0.0])

    res0 = slerp(v0, v1, 0.0)
    assert torch.allclose(res0, v0, atol=1e-6)

    res1 = slerp(v0, v1, 1.0)
    assert torch.allclose(res1, v1, atol=1e-6)

    res_mid = slerp(v0, v1, 0.5)
    expected = torch.tensor([1.0 / math.sqrt(2), 1.0 / math.sqrt(2), 0.0])
    assert torch.allclose(res_mid, expected, atol=1e-5), "slerp mid of orthogonal vectors"
    assert math.isclose(torch.norm(res_mid).item(), 1.0, abs_tol=1e-5), "slerp must preserve unit norm"


def test_slerp_collinear_fallback():
    # 同向共线向量
    v0 = torch.tensor([1.0, 0.0, 0.0])
    v1 = torch.tensor([1.0, 0.0, 0.0])
    res = slerp(v0, v1, 0.5)
    assert torch.allclose(res, v0, atol=1e-6)

    # 反向共线向量
    v_opp = torch.tensor([-1.0, 0.0, 0.0])
    res_opp = slerp(v0, v_opp, 0.5)
    # 不应出现 NaN，且模长为 1
    assert not torch.isnan(res_opp).any()
    assert math.isclose(torch.norm(res_opp).item(), 1.0, abs_tol=1e-4)


def test_fuse_pair_identical_inputs():
    """两源相同时，各配置输出必须等于源向量"""
    v0 = torch.randn(2048)
    mu = torch.randn(2048)

    for config in ["C1", "C2", "C3", "C4"]:
        fused = fuse_pair(v0, v0, alpha=0.5, config=config, mu=mu)
        assert torch.allclose(fused, v0, atol=1e-5), f"Config {config} failed for identical inputs"


def test_fuse_pair_norm_properties():
    """检验 C1 ~ C4 的范数与残差范数保持特性"""
    # 构造两个正交且等范数 (norm=10.0) 的向量
    v0 = torch.zeros(2048)
    v0[0] = 10.0
    v1 = torch.zeros(2048)
    v1[1] = 10.0

    mu = torch.zeros(2048)  # 此处设零向量以便解析对比

    # C1 (raw lerp, 不处理范数): 中点模长应当收缩为 10 / sqrt(2) ≈ 7.071 (收缩约 29.3%)
    fused_c1 = fuse_pair(v0, v1, alpha=0.5, config="C1")
    expected_c1_norm = 10.0 / math.sqrt(2)
    assert math.isclose(torch.norm(fused_c1).item(), expected_c1_norm, rel_tol=1e-3)

    # C2 (raw slerp, 算术均值恢复): 中点模长必须严格保持为 10.0
    fused_c2 = fuse_pair(v0, v1, alpha=0.5, config="C2")
    assert math.isclose(torch.norm(fused_c2).item(), 10.0, rel_tol=1e-4)

    # C3/C4 (去均值空间, 残差范数恢复)
    mu_real = torch.randn(2048) * 0.5
    fused_c3 = fuse_pair(v0, v1, alpha=0.5, config="C3", mu=mu_real)
    target_r_norm = 0.5 * torch.norm(v0 - mu_real).item() + 0.5 * torch.norm(v1 - mu_real).item()
    actual_r_norm_c3 = torch.norm(fused_c3 - mu_real).item()
    assert math.isclose(actual_r_norm_c3, target_r_norm, rel_tol=1e-4), "C3 must restore residual norm"

    fused_c4 = fuse_pair(v0, v1, alpha=0.5, config="C4", mu=mu_real)
    actual_r_norm_c4 = torch.norm(fused_c4 - mu_real).item()
    assert math.isclose(actual_r_norm_c4, target_r_norm, rel_tol=1e-4), "C4 must restore residual norm"


def test_fuse_missing_mu_error():
    v0 = torch.randn(2048)
    v1 = torch.randn(2048)
    with pytest.raises(ValueError):
        fuse_pair(v0, v1, alpha=0.5, config="C3", mu=None)
    with pytest.raises(ValueError):
        fuse_pair(v0, v1, alpha=0.5, config="C4", mu=None)


def test_fuse_embeddings_multi_source():
    v0 = torch.randn(2048)
    v1 = torch.randn(2048)
    v2 = torch.randn(2048)
    mu = torch.randn(2048)

    embs = [v0, v1, v2]
    weights = [0.2, 0.5, 0.3]

    for config in ["C1", "C2", "C3", "C4"]:
        fused = fuse_embeddings(embs, weights, config=config, mu=mu)
        assert fused.shape == (2048,)
        assert not torch.isnan(fused).any()
