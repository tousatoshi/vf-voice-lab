"""
vf_fusion/fuse.py - 说话人向量融合核心算子
支持 C1 ~ C4 配置，并为 C3/C4 引入 residual_boost (s ∈ [1.0, 1.25]) 残差模长可控增强
"""

import math
from typing import List, Optional, Union
import torch


def lerp(v0: torch.Tensor, v1: torch.Tensor, alpha: float) -> torch.Tensor:
    """线性插值: (1 - alpha) * v0 + alpha * v1"""
    return (1.0 - alpha) * v0 + alpha * v1


def slerp(v0: torch.Tensor, v1: torch.Tensor, alpha: float, eps: float = 1e-7) -> torch.Tensor:
    """球面线性插值 (Spherical Linear Interpolation)

    Args:
        v0: 起始单位向量 (D,)
        v1: 终止单位向量 (D,)
        alpha: 插值权重 [0, 1]
        eps: 数值稳定容差
    Returns:
        插值后的单位向量 (D,)
    """
    n0 = torch.norm(v0)
    n1 = torch.norm(v1)
    if n0 < eps or n1 < eps:
        res = lerp(v0, v1, alpha)
        n_res = torch.norm(res)
        return res / (n_res + eps)

    u0 = v0 / n0
    u1 = v1 / n1

    dot = torch.sum(u0 * u1).clamp(-1.0 + eps, 1.0 - eps)

    # 同向共线或极近夹角: 直接线性插值避免除零
    if dot > 1.0 - 1e-6:
        res = lerp(u0, u1, alpha)
        return res / torch.norm(res)

    # 反向共线: 平滑回退到正交插值或线性插值
    if dot < -1.0 + 1e-6:
        res = lerp(u0, u1, alpha)
        n_res = torch.norm(res)
        if n_res > eps:
            return res / n_res
        ortho = torch.zeros_like(u0)
        ortho[0] = 1.0
        if abs(torch.sum(ortho * u0).item()) > 0.9:
            ortho = torch.zeros_like(u0)
            ortho[1] = 1.0
        ortho = ortho - torch.sum(ortho * u0) * u0
        return ortho / torch.norm(ortho)

    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)

    scale0 = torch.sin((1.0 - alpha) * omega) / sin_omega
    scale1 = torch.sin(alpha * omega) / sin_omega

    res = scale0 * u0 + scale1 * u1
    return res / torch.norm(res)


def fuse_pair(
    v0: torch.Tensor,
    v1: torch.Tensor,
    alpha: float,
    config: str = "C2",
    mu: Optional[torch.Tensor] = None,
    residual_boost: float = 1.0,
    eps: float = 1e-7,
) -> torch.Tensor:
    """两源说话人向量融合算子

    配置定义:
      - C1: raw 空间, lerp, 不处理范数 (对照基线)
      - C2: raw 空间, slerp, 算术均值恢复范数 (远音高/跨性别推荐)
      - C3: 去均值空间, lerp/slerp, 恢复残差范数 × residual_boost (同性别近音高推荐, 消除残差稀释)
      - C4: 去均值空间, slerp, 恢复残差范数 × residual_boost

    Args:
        v0: 声源 A 的 embedding (D,)
        v1: 声源 B 的 embedding (D,)
        alpha: B 的权重占比 [0.0, 1.0]
        config: 'C1' | 'C2' | 'C3' | 'C4'
        mu: 全局均值向量 (D,)，C3/C4 必须提供 (推荐 μ_pool)
        residual_boost: 残差模长增强系数 (默认 1.0, 推荐 1.0 ~ 1.25, 消除中点稀释)
        eps: 数值保护容差
    """
    assert 0.0 <= alpha <= 1.0, f"alpha must be in [0, 1], got {alpha}"
    config = config.upper()
    assert config in ["C1", "C2", "C3", "C4"], f"Unknown config: {config}"

    v0_f = v0.float()
    v1_f = v1.float()

    if alpha <= 0.0:
        return v0_f.to(v0.dtype)
    if alpha >= 1.0:
        return v1_f.to(v1.dtype)

    norm0 = torch.norm(v0_f)
    norm1 = torch.norm(v1_f)

    if config == "C1":
        # raw + lerp, 不处理范数
        fused = lerp(v0_f, v1_f, alpha)

    elif config == "C2":
        # raw + slerp + 恢复算术范数
        u_fused = slerp(v0_f, v1_f, alpha, eps=eps)
        target_norm = (1.0 - alpha) * norm0 + alpha * norm1
        fused = u_fused * target_norm

    elif config == "C3":
        # 去均值 + lerp + 恢复残差范数 * residual_boost
        if mu is None:
            raise ValueError("Config 'C3' requires mu vector to center embeddings.")
        mu_f = mu.float()
        r0 = v0_f - mu_f
        r1 = v1_f - mu_f
        nr0 = torch.norm(r0)
        nr1 = torch.norm(r1)

        r_lerp = lerp(r0, r1, alpha)
        nr_lerp = torch.norm(r_lerp)
        target_r_norm = ((1.0 - alpha) * nr0 + alpha * nr1) * float(residual_boost)

        if nr_lerp < eps:
            r_fused = torch.zeros_like(r_lerp)
        else:
            r_fused = (r_lerp / nr_lerp) * target_r_norm
        fused = mu_f + r_fused

    elif config == "C4":
        # 去均值 + slerp + 恢复残差范数 * residual_boost
        if mu is None:
            raise ValueError("Config 'C4' requires mu vector to center embeddings.")
        mu_f = mu.float()
        r0 = v0_f - mu_f
        r1 = v1_f - mu_f
        nr0 = torch.norm(r0)
        nr1 = torch.norm(r1)

        u_r = slerp(r0, r1, alpha, eps=eps)
        target_r_norm = ((1.0 - alpha) * nr0 + alpha * nr1) * float(residual_boost)
        r_fused = u_r * target_r_norm
        fused = mu_f + r_fused

    return fused.to(v0.dtype)


def fuse_embeddings(
    embs: List[torch.Tensor],
    weights: List[float],
    config: str = "C2",
    mu: Optional[torch.Tensor] = None,
    residual_boost: float = 1.0,
    eps: float = 1e-7,
) -> torch.Tensor:
    """通用多声源加权融合算子 (支持 N>=2, 含三源融合加权)"""
    assert len(embs) >= 1, "embs must not be empty"
    assert len(embs) == len(weights), "embs and weights must have the same length"

    if len(embs) == 1:
        return embs[0].clone()

    w_sum = sum(weights)
    assert w_sum > 0, "sum of weights must be positive"
    norm_w = [w / w_sum for w in weights]

    if len(embs) == 2:
        return fuse_pair(
            embs[0], embs[1], alpha=norm_w[1], config=config, mu=mu, residual_boost=residual_boost, eps=eps
        )

    config = config.upper()
    E = torch.stack([e.float() for e in embs])  # (N, D)
    w_t = torch.tensor(norm_w, dtype=torch.float32, device=E.device)  # (N,)

    if config in ["C1", "C2"]:
        norms = torch.norm(E, dim=-1)
        target_norm = torch.sum(w_t * norms)
        if config == "C1":
            fused = torch.sum(w_t[:, None] * E, dim=0)
        else:
            U = E / (norms[:, None] + eps)
            u_fused = torch.sum(w_t[:, None] * U, dim=0)
            u_fused = u_fused / (torch.norm(u_fused) + eps)
            fused = u_fused * target_norm
        return fused.to(embs[0].dtype)

    elif config in ["C3", "C4"]:
        if mu is None:
            raise ValueError(f"Config {config} requires mu")
        mu_f = mu.float()
        R = E - mu_f[None, :]
        r_norms = torch.norm(R, dim=-1)
        target_r_norm = torch.sum(w_t * r_norms) * float(residual_boost)

        if config == "C3":
            r_lerp = torch.sum(w_t[:, None] * R, dim=0)
            nr_lerp = torch.norm(r_lerp)
            if nr_lerp < eps:
                r_fused = torch.zeros_like(r_lerp)
            else:
                r_fused = (r_lerp / nr_lerp) * target_r_norm
        else:
            U_r = R / (r_norms[:, None] + eps)
            u_r = torch.sum(w_t[:, None] * U_r, dim=0)
            u_r = u_r / (torch.norm(u_r) + eps)
            r_fused = u_r * target_r_norm

        fused = mu_f + r_fused
        return fused.to(embs[0].dtype)

    raise ValueError(f"Unknown config: {config}")
