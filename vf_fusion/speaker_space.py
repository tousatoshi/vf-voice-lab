"""
vf_fusion/speaker_space.py - 说话人空间统计与均值中心化管理模块
管理三种均值 (μ_JVS, μ_pool, none)、输出去均值空间统计并实现残差缩放算子
"""

import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch


def load_mu(
    mu_type: str = "pool",
    pool_embs: Optional[Dict[str, torch.Tensor]] = None,
    mu_path: str = "test_data/mu_ja.pt",
) -> Tuple[torch.Tensor, str]:
    """加载或计算全局均值向量 μ"""
    mu_type = mu_type.lower()
    if mu_type == "none":
        return torch.zeros(2048, dtype=torch.float32), "none (零向量/不中心化)"

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    if mu_type == "jvs":
        real_mu_path = mu_path if os.path.isabs(mu_path) else os.path.join(repo_root, mu_path)
        if not os.path.exists(real_mu_path):
            raise FileNotFoundError(f"JVS mu file not found: {real_mu_path}")
        mu = torch.load(real_mu_path, weights_only=True)
        if isinstance(mu, np.ndarray):
            mu = torch.from_numpy(mu)
        return mu.float().squeeze(), "μ_JVS (JVS 30人临时估计)"

    if mu_type == "pool":
        if pool_embs is None or len(pool_embs) == 0:
            cand_paths = [
                os.path.join(repo_root, "test_data", "s0_pool_embs.pt"),
                os.path.join(repo_root, "test_data", "mu_ja.pt"),
            ]
            for p in cand_paths:
                if os.path.exists(p):
                    loaded = torch.load(p, weights_only=True)
                    if isinstance(loaded, dict):
                        pool_embs = loaded
                        break
                    elif isinstance(loaded, torch.Tensor):
                        return loaded.float().squeeze(), "μ_pool (全局说话人池预存均值)"
                    elif isinstance(loaded, np.ndarray):
                        return torch.from_numpy(loaded).float().squeeze(), "μ_pool (全局说话人池预存均值)"

        if pool_embs is not None and len(pool_embs) > 0:
            embs_tensor = torch.stack([e.float().squeeze() for e in pool_embs.values()])
            mu = torch.mean(embs_tensor, dim=0)
            return mu, f"μ_pool ({len(pool_embs)}条冻结设计声源全局均值)"

        raise ValueError("Computing μ_pool requires pool_embs dictionary, but no cache found in test_data/")

    raise ValueError(f"Unknown mu_type: {mu_type}")


def scale_residual(emb: torch.Tensor, mu: torch.Tensor, s: float) -> torch.Tensor:
    """残差缩放算子: e = μ + s * (e - μ)"""
    emb_f = emb.float()
    mu_f = mu.float()
    residual = emb_f - mu_f
    scaled = mu_f + s * residual
    return scaled.to(emb.dtype)


def compute_space_statistics(
    embs: Dict[str, torch.Tensor],
    mu: torch.Tensor,
    mu_name: str = "μ",
) -> Dict[str, Union[float, Dict[str, float]]]:
    keys = list(embs.keys())
    E = torch.stack([embs[k].float().squeeze() for k in keys])
    N = len(keys)

    raw_norms = torch.norm(E, dim=-1)
    raw_U = E / (raw_norms[:, None] + 1e-7)
    raw_cos_mat = torch.mm(raw_U, raw_U.t())

    triu_indices = torch.triu_indices(N, N, offset=1)
    raw_cos_pairs = raw_cos_mat[triu_indices[0], triu_indices[1]].cpu().numpy()

    mu_f = mu.float().squeeze()
    R = E - mu_f[None, :]
    res_norms = torch.norm(R, dim=-1)
    res_U = R / (res_norms[:, None] + 1e-7)
    res_cos_mat = torch.mm(res_U, res_U.t())
    res_cos_pairs = res_cos_mat[triu_indices[0], triu_indices[1]].cpu().numpy()

    raw_shrinkages = []
    res_shrinkages = []
    for i in range(len(triu_indices[0])):
        idx0 = triu_indices[0][i].item()
        idx1 = triu_indices[1][i].item()

        v0 = E[idx0]
        v1 = E[idx1]
        mid_raw = 0.5 * (v0 + v1)
        expected_raw_norm = 0.5 * (raw_norms[idx0] + raw_norms[idx1])
        raw_shrink = 1.0 - (torch.norm(mid_raw) / expected_raw_norm).item()
        raw_shrinkages.append(raw_shrink)

        r0 = R[idx0]
        r1 = R[idx1]
        mid_res = 0.5 * (r0 + r1)
        expected_res_norm = 0.5 * (res_norms[idx0] + res_norms[idx1])
        if expected_res_norm.item() > 1e-6:
            res_shrink = 1.0 - (torch.norm(mid_res) / expected_res_norm).item()
        else:
            res_shrink = 0.0
        res_shrinkages.append(res_shrink)

    raw_shrink_arr = np.array(raw_shrinkages)
    res_shrink_arr = np.array(res_shrinkages)

    stats = {
        "mu_name": mu_name,
        "raw_norm_mean": float(torch.mean(raw_norms).item()),
        "raw_cosine": {
            "min": float(np.min(raw_cos_pairs)),
            "max": float(np.max(raw_cos_pairs)),
            "mean": float(np.mean(raw_cos_pairs)),
            "median": float(np.median(raw_cos_pairs)),
            "std": float(np.std(raw_cos_pairs)),
        },
        "residual_norm_mean": float(torch.mean(res_norms).item()),
        "residual_cosine": {
            "min": float(np.min(res_cos_pairs)),
            "max": float(np.max(res_cos_pairs)),
            "mean": float(np.mean(res_cos_pairs)),
            "median": float(np.median(res_cos_pairs)),
            "std": float(np.std(res_cos_pairs)),
        },
        "midpoint_raw_shrinkage_mean": float(np.mean(raw_shrink_arr) * 100.0),
        "midpoint_residual_shrinkage_mean": float(np.mean(res_shrink_arr) * 100.0),
    }

    return stats


def extract_acoustic_features_parselmouth(
    audio_or_path: Union[str, np.ndarray],
    sr: Optional[int] = None,
    min_pitch: float = 75.0,
    max_pitch: float = 600.0,
) -> Dict[str, float]:
    """使用 Parselmouth / Praat 提取客观声学量 (方案 §5.5)

    Returns:
        {
            "pitch": 中位基频 F0 (Hz),
            "brightness": 频谱质心 (Hz),
            "breathiness": 谐噪比 HNR (dB),
            "formant": 共振峰综合指标 (F1+F2均值, Hz)
        }
    """
    import parselmouth
    import librosa

    if isinstance(audio_or_path, str):
        sound = parselmouth.Sound(audio_or_path)
        wav = sound.values.squeeze().astype(np.float32)
        actual_sr = int(sound.sampling_frequency)
    else:
        if sr is None:
            raise ValueError("sr must be provided when audio is numpy array")
        wav = np.array(audio_or_path, dtype=np.float32)
        if wav.ndim > 1:
            wav = np.mean(wav, axis=-1)
        actual_sr = int(sr)
        sound = parselmouth.Sound(wav, sampling_frequency=actual_sr)

    # 1. 音高 (Pitch / F0 median)
    pitch_obj = sound.to_pitch(time_step=0.01, pitch_floor=min_pitch, pitch_ceiling=max_pitch)
    f0_arr = pitch_obj.selected_array["frequency"]
    voiced = f0_arr[f0_arr > 0]
    pitch_val = float(np.median(voiced)) if len(voiced) > 0 else 200.0

    # 2. 明亮度 (Brightness / Spectral Centroid)
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=wav, sr=actual_sr)))

    # 3. 气声度 / 谐噪比 (Breathiness / HNR)
    try:
        harmonicity = sound.to_harmonicity(time_step=0.01, minimum_pitch=min_pitch)
        hnr_vals = harmonicity.values[harmonicity.values > -100]
        hnr_val = float(np.mean(hnr_vals)) if len(hnr_vals) > 0 else 15.0
    except Exception:
        hnr_val = 15.0

    # 4. 共振峰 (Formant)
    try:
        formant_obj = sound.to_formant_burg(max_number_of_formants=5, maximum_formant=5500.0)
        times = np.linspace(0, sound.duration, 50)
        f1_list = [formant_obj.get_value_at_time(1, t) for t in times]
        f2_list = [formant_obj.get_value_at_time(2, t) for t in times]
        valid_f1 = [v for v in f1_list if not np.isnan(v)]
        valid_f2 = [v for v in f2_list if not np.isnan(v)]
        mean_f1 = float(np.mean(valid_f1)) if valid_f1 else 500.0
        mean_f2 = float(np.mean(valid_f2)) if valid_f2 else 1500.0
        formant_val = 0.5 * (mean_f1 + mean_f2)
    except Exception:
        formant_val = 1000.0

    return {
        "pitch": float(pitch_val),
        "brightness": float(centroid),
        "breathiness": float(hnr_val),
        "formant": float(formant_val),
    }


def fit_attribute_axis(
    embeddings: np.ndarray,
    feature_values: np.ndarray,
    alpha_ridge: float = 1.0,
) -> np.ndarray:
    """使用岭回归 (Ridge) 拟合 embedding -> 声学量方向向量 d_attr (方案 §5.5)

    Args:
        embeddings: (M, 2048) 各说话人向量
        feature_values: (M,) 对应的客观声学量数值
        alpha_ridge: 正则化系数

    Returns:
        d_attr: (2048,) L2 归一化的单位方向向量
    """
    from sklearn.linear_model import Ridge

    X = np.array(embeddings, dtype=np.float64)
    y = np.array(feature_values, dtype=np.float64)

    # 标准化 y
    std_y = np.std(y)
    if std_y > 1e-7:
        y_norm = (y - np.mean(y)) / std_y
    else:
        y_norm = y - np.mean(y)

    ridge = Ridge(alpha=alpha_ridge)
    ridge.fit(X, y_norm)

    coef = ridge.coef_.astype(np.float32)
    norm = np.linalg.norm(coef)
    if norm > 1e-7:
        d_attr = coef / norm
    else:
        d_attr = np.zeros_like(coef)

    return d_attr


def steer_embedding(
    emb: torch.Tensor,
    d_attr: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """沿属性轴偏移并重新匹配范数 (方案 §5.5)
    e_new = (e + beta * d_attr), 保持 ||e_new|| == ||e||
    """
    orig_dtype = emb.dtype
    e_f = emb.float()
    orig_norm = torch.norm(e_f)

    d_f = d_attr.float().to(device=emb.device)
    d_norm = torch.norm(d_f)
    if d_norm > 1e-7:
        d_u = d_f / d_norm
    else:
        d_u = d_f

    e_shifted = e_f + float(beta) * d_u
    new_norm = torch.norm(e_shifted)
    if new_norm > 1e-7:
        e_steered = e_shifted * (orig_norm / new_norm)
    else:
        e_steered = e_shifted

    return e_steered.to(orig_dtype)

