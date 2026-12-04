"""
vf_fusion/calibrate.py - 闭环校准与多源占比控制引擎
实现:
1. 端点归一化度量 t_tilde = (t_hat - t0) / (t1 - t0)
2. 基于 IsotonicRegression 的单调校准曲线拟合与反查 alpha_for_position
3. 闭环验证实验与邻域微调重采样机制 (|t_tilde - t_req| <= 0.08)
4. 多源 (N > 2) 乘性权重更新校准 w_i <- w_i * (t_i / t_hat_i)^eta
"""

import json
import math
import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import scipy.stats
import torch
from sklearn.isotonic import IsotonicRegression

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CALIBRATIONS_DIR = os.environ.get("VF_CALIBRATIONS_DIR", os.path.join(REPO_ROOT, "calibrations"))


class VoiceCalibrator:
    """闭环校准与位置反查引擎"""

    def __init__(self, calibrations_dir: str = CALIBRATIONS_DIR):
        self.calibrations_dir = calibrations_dir
        os.makedirs(self.calibrations_dir, exist_ok=True)
        self.cached_curves: Dict[str, dict] = {}

    @staticmethod
    def normalize_position(
        t_hat: float,
        t0: float,
        t1: float,
        eps: float = 1e-6,
    ) -> float:
        """端点归一化位置度量 (方案 §5.3, v1.4)
        t_tilde = (t_hat - t0) / max(t1 - t0, eps)
        """
        span = max(t1 - t0, eps)
        t_tilde = (t_hat - t0) / span
        return float(np.clip(t_tilde, 0.0, 1.0))

    @staticmethod
    def fit_isotonic_curve(
        alphas: List[float],
        t_tildes: List[float],
    ) -> Tuple[IsotonicRegression, List[Dict[str, float]], float]:
        """使用单调等渗回归拟合 alpha -> t_tilde 曲线

        Returns:
            iso: 拟合后的 IsotonicRegression 实例
            grid_points: 21点均匀网格插值 [{alpha, fitted_t_tilde}]
            spearman_rho: 单调性相关系数
        """
        alphas_arr = np.array(alphas, dtype=np.float64)
        t_tildes_arr = np.array(t_tildes, dtype=np.float64)

        # 单调等渗拟合
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True)
        iso.fit(alphas_arr, t_tildes_arr)

        # 计算 Spearman rho
        res = scipy.stats.spearmanr(alphas_arr, t_tildes_arr)
        rho = float(res.correlation) if hasattr(res, "correlation") else float(res[0])
        if np.isnan(rho):
            rho = 1.0

        # 生成 21 点反查网格 (0.00 ~ 1.00, step 0.05)
        grid_alphas = np.linspace(0.0, 1.0, 21)
        fitted_t = iso.predict(grid_alphas)
        grid_points = [
            {"alpha": round(float(a), 4), "fitted_t_tilde": round(float(t), 4)}
            for a, t in zip(grid_alphas, fitted_t)
        ]

        return iso, grid_points, rho

    def alpha_for_position(
        self_or_curve,
        curve_or_treq: Union[dict, List[Dict[str, float]], IsotonicRegression, str, float],
        t_req: Optional[float] = None,
    ) -> float:
        """给定用户目标请求位置 t_req in [0, 1]，反查最佳融合权重 alpha*
        既支持作为静态方法: VoiceCalibrator.alpha_for_position(curve, 0.5)
        也支持作为实例方法: calibrator.alpha_for_position("F1_F6", 0.5) 或 calibrator.alpha_for_position(curve, 0.5)
        """
        # 判断调用形态
        if isinstance(self_or_curve, VoiceCalibrator):
            self = self_or_curve
            target_curve = curve_or_treq
            req_val = float(t_req if t_req is not None else 0.5)
            if isinstance(target_curve, str):
                loaded = self.load_calibration(target_curve)
                if not loaded:
                    pair_clean = target_curve.replace("cal_", "").replace(".json", "")
                    loaded = self.load_calibration(pair_clean)
                target_curve = loaded if loaded else {}
        else:
            target_curve = self_or_curve
            req_val = float(curve_or_treq if curve_or_treq is not None else 0.5)
            if isinstance(target_curve, str):
                cal_p = os.path.join(CALIBRATIONS_DIR, f"cal_{target_curve}.json")
                if not os.path.exists(cal_p):
                    cal_p = os.path.join(CALIBRATIONS_DIR, f"{target_curve}.json")
                if os.path.exists(cal_p):
                    with open(cal_p, "r", encoding="utf-8") as f:
                        target_curve = json.load(f)
                else:
                    target_curve = {}

        t_req = float(np.clip(req_val, 0.0, 1.0))

        if isinstance(target_curve, dict):
            grid = target_curve.get("isotonic_fit_grid", [])
        elif isinstance(target_curve, list):
            grid = target_curve
        elif hasattr(target_curve, "predict"):
            alphas = np.linspace(0.0, 1.0, 101)
            t_vals = target_curve.predict(alphas)
            idx = int(np.argmin(np.abs(t_vals - t_req)))
            return float(alphas[idx])
        else:
            return t_req

        if not grid:
            return t_req

        alphas = [p["alpha"] for p in grid]
        t_vals = [p["fitted_t_tilde"] for p in grid]

        # 边界保护
        if t_req <= t_vals[0]:
            return float(alphas[0])
        if t_req >= t_vals[-1]:
            return float(alphas[-1])

        # 线性插值反查
        for i in range(len(grid) - 1):
            t_low = t_vals[i]
            t_high = t_vals[i + 1]
            if t_low <= t_req <= t_high:
                if abs(t_high - t_low) < 1e-7:
                    return float(alphas[i])
                ratio = (t_req - t_low) / (t_high - t_low)
                alpha_star = alphas[i] + ratio * (alphas[i + 1] - alphas[i])
                return float(np.clip(alpha_star, 0.0, 1.0))

        return t_req

    @staticmethod
    def multi_source_weight_update(
        current_weights: List[float],
        measured_shares: List[float],
        target_shares: List[float],
        eta: float = 0.5,
        eps: float = 1e-6,
    ) -> List[float]:
        """多源 (N > 2) 乘性更新校准 (方案 §5.3)
        w_i <- w_i * (t_i / max(t_hat_i, eps))^eta, 并归一化使 sum(w) = 1
        """
        assert len(current_weights) == len(measured_shares) == len(target_shares)
        w_arr = np.array(current_weights, dtype=np.float64)
        t_meas = np.array(measured_shares, dtype=np.float64)
        t_targ = np.array(target_shares, dtype=np.float64)

        ratio = t_targ / np.maximum(t_meas, eps)
        new_w = w_arr * np.power(ratio, eta)
        total = np.sum(new_w)
        if total > eps:
            new_w = new_w / total
        else:
            new_w = np.ones_like(new_w) / len(new_w)

        return [round(float(x), 4) for x in new_w]

    def save_calibration(self, pair_id: str, data: dict):
        path = os.path.join(self.calibrations_dir, f"cal_{pair_id}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        self.cached_curves[pair_id] = data

    def load_calibration(self, pair_id: str) -> Optional[dict]:
        if pair_id in self.cached_curves:
            return self.cached_curves[pair_id]
        path = os.path.join(self.calibrations_dir, f"cal_{pair_id}.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.cached_curves[pair_id] = data
            return data
        return None

    def generate_and_save_calibration(
        self,
        src_a: str,
        src_b: str,
        measured_points: List[Tuple[float, float]],
        voice_id: Optional[str] = None,
        operator: str = "C3",
    ) -> List[str]:
        """为新声源对与新注册资产自动拟合等渗回归曲线并落盘校准文件

        Args:
            src_a: 声源 A ID
            src_b: 声源 B ID
            measured_points: 采样实测点列表 [(alpha, t_tilde), ...]
            voice_id: 注册资产 Voice ID
            operator: 融合算子 (如 C3)
        """
        pts = {}
        for a, t in measured_points:
            pts[float(a)] = float(t)
        # 补齐端点
        pts[0.0] = 0.0
        pts[1.0] = 1.0
        sorted_alphas = sorted(pts.keys())
        sorted_t_tildes = [pts[a] for a in sorted_alphas]

        iso, grid_points, rho = self.fit_isotonic_curve(sorted_alphas, sorted_t_tildes)

        data = {
            "pair_id": f"{src_a}_{src_b}",
            "pair_key": f"{src_a}_{src_b}",
            "voice_id": voice_id or f"{src_a}_{src_b}",
            "spk_a": src_a,
            "spk_b": src_b,
            "source_a": src_a,
            "source_b": src_b,
            "config": operator,
            "operator": operator,
            "sample_points": [{"alpha": round(a, 4), "t_tilde": round(t, 4)} for a, t in zip(sorted_alphas, sorted_t_tildes)],
            "isotonic_fit_grid": grid_points,
            "spearman_rho": round(rho, 4),
            "monotonic": bool(rho >= 0.90),
        }

        saved_paths = []
        p1 = os.path.join(self.calibrations_dir, f"cal_{src_a}_{src_b}.json")
        with open(p1, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        saved_paths.append(p1)
        self.cached_curves[f"{src_a}_{src_b}"] = data

        if voice_id:
            safe_vid = voice_id.replace("/", "_")
            p2 = os.path.join(self.calibrations_dir, f"cal_{safe_vid}_{src_a}_{src_b}.json")
            with open(p2, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            saved_paths.append(p2)
            self.cached_curves[f"{safe_vid}_{src_a}_{src_b}"] = data

        return saved_paths
