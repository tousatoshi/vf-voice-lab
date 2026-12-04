"""
vf_fusion/verifiers.py - 双说话人验证器规范封装与去均值度量引擎
1. 封装 SpeechBrain spkrec-ecapa-voxceleb (主) 与 WavLM-base-plus-sv (辅)
2. 内置验证器空间去均值 (μ_v) 机制，支持 raw 余弦与去均值余弦双输出
3. 严格执行双验证器同向采信，分歧过大时予以标记
"""

import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import soundfile as sf
import librosa

try:
    from speechbrain.inference.speaker import SpeakerRecognition
except ImportError:
    try:
        from speechbrain.pretrained import SpeakerRecognition
    except ImportError:
        SpeakerRecognition = None

from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

from vf_service.config import (
    REPO_ROOT,
    VALIDATOR_MEANS_PATH,
    get_ecapa_model_path,
    get_wavlm_model_path,
)

DEFAULT_ECAPA_PATH = get_ecapa_model_path()
DEFAULT_WAVLM_PATH = get_wavlm_model_path()


class DualVerifier:
    def __init__(
        self,
        ecapa_path: Optional[str] = None,
        wavlm_path: Optional[str] = None,
        device: str = "cuda:0",
        means_cache_path: Optional[str] = None,
    ):
        if torch.cuda.is_available() and "cuda" in device:
            self.device = "cuda:0" if ":" not in device else device
        else:
            self.device = "cpu"
        self.ecapa_path = ecapa_path or get_ecapa_model_path()
        self.wavlm_path = wavlm_path or get_wavlm_model_path()

        resolved_means = means_cache_path if means_cache_path is not None else str(VALIDATOR_MEANS_PATH)
        if resolved_means and not os.path.isabs(resolved_means) and not os.path.exists(resolved_means):
            repo_cand = str(REPO_ROOT / resolved_means)
            if os.path.exists(repo_cand):
                resolved_means = repo_cand
        self.means_cache_path = resolved_means

        self.mu_ecapa: Optional[np.ndarray] = None
        self.mu_wavlm: Optional[np.ndarray] = None

        self._load_models()
        if self.means_cache_path and os.path.exists(self.means_cache_path):
            self.load_validator_means(self.means_cache_path)

    def _load_models(self):
        if not os.path.exists(self.ecapa_path):
            raise FileNotFoundError(f"ECAPA model not found at {self.ecapa_path}")
        if not os.path.exists(self.wavlm_path):
            raise FileNotFoundError(f"WavLM model not found at {self.wavlm_path}")

        print(f"[DualVerifier] 加载 ECAPA 验证器: {self.ecapa_path} -> {self.device}")
        # 强制覆盖 hyperparams.yaml 中的 pretrained_path，确保 100% 本地离线加载不联网访问 HF
        self.ecapa = SpeakerRecognition.from_hparams(
            source=self.ecapa_path,
            savedir=self.ecapa_path,
            overrides={"pretrained_path": self.ecapa_path},
            run_opts={"device": self.device},
        )

        print(f"[DualVerifier] 加载 WavLM 验证器: {self.wavlm_path} -> {self.device}")
        self.wavlm_feat = AutoFeatureExtractor.from_pretrained(self.wavlm_path, local_files_only=True)
        self.wavlm_model = (
            AutoModelForAudioXVector.from_pretrained(self.wavlm_path, local_files_only=True)
            .to(device=self.device)
            .eval()
        )

    def offload_to_cpu(self):
        """将验证器权重从 GPU 卸载到 CPU，释放显存"""
        try:
            if hasattr(self, "wavlm_model") and self.wavlm_model is not None:
                self.wavlm_model.to("cpu")
            if hasattr(self, "ecapa") and self.ecapa is not None and hasattr(self.ecapa, "mods"):
                self.ecapa.mods.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def load_to_gpu(self):
        """将验证器权重加载回 GPU"""
        try:
            if hasattr(self, "wavlm_model") and self.wavlm_model is not None:
                self.wavlm_model.to(self.device)
            if hasattr(self, "ecapa") and self.ecapa is not None and hasattr(self.ecapa, "mods"):
                self.ecapa.mods.to(self.device)
        except Exception:
            pass

    def extract_features(
        self,
        audio_or_path: Union[str, np.ndarray, torch.Tensor],
        sr: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """提取归一化的 ECAPA 与 WavLM 特征向量
        Returns:
            e_ecapa: (192,) L2归一化 numpy array
            e_wavlm: (512,) L2归一化 numpy array
        """
        self.load_to_gpu()
        if isinstance(audio_or_path, str):
            wav, in_sr = sf.read(audio_or_path)
        elif isinstance(audio_or_path, torch.Tensor):
            wav = audio_or_path.detach().cpu().numpy()
            in_sr = sr
        else:
            wav = np.array(audio_or_path)
            in_sr = sr

        if in_sr is None:
            raise ValueError("sr must be provided when audio is numpy array or tensor")

        if wav.ndim > 1:
            wav = np.mean(wav, axis=-1)
        wav = wav.astype(np.float32)

        # 验证器统一采样率 16000
        if in_sr != 16000:
            w16 = librosa.resample(wav, orig_sr=in_sr, target_sr=16000)
        else:
            w16 = wav

        # 1. ECAPA
        t_ecapa = torch.from_numpy(w16).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            e_ecapa = self.ecapa.encode_batch(t_ecapa).squeeze().detach().cpu().numpy()
        norm_ecapa = np.linalg.norm(e_ecapa)
        if norm_ecapa > 1e-7:
            e_ecapa = e_ecapa / norm_ecapa

        # 2. WavLM
        inputs = self.wavlm_feat(w16, sampling_rate=16000, return_tensors="pt").to(self.device)
        with torch.no_grad():
            e_wavlm = self.wavlm_model(**inputs).embeddings.squeeze().cpu().numpy()
        norm_wavlm = np.linalg.norm(e_wavlm)
        if norm_wavlm > 1e-7:
            e_wavlm = e_wavlm / norm_wavlm

        return e_ecapa, e_wavlm

    def compute_and_cache_pool_means(
        self,
        s0_audio_dict: Dict[str, str],
        cache_path: str = "eval/validator_means.pt",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """提取 14 条 S0 在 ECAPA 与 WavLM 空间的均值向量 μ_v 并缓存"""
        ecapa_list = []
        wavlm_list = []

        print(f"[DualVerifier] 计算 {len(s0_audio_dict)} 条声源在验证器空间的全局均值 μ_v...")
        for spk_id, wav_path in s0_audio_dict.items():
            e_ecapa, e_wavlm = self.extract_features(wav_path)
            ecapa_list.append(e_ecapa)
            wavlm_list.append(e_wavlm)

        mu_ecapa = np.mean(np.stack(ecapa_list), axis=0)
        mu_wavlm = np.mean(np.stack(wavlm_list), axis=0)

        self.mu_ecapa = mu_ecapa
        self.mu_wavlm = mu_wavlm

        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(
            {
                "mu_ecapa": torch.from_numpy(mu_ecapa),
                "mu_wavlm": torch.from_numpy(mu_wavlm),
                "num_sources": len(s0_audio_dict),
                "source_ids": list(s0_audio_dict.keys()),
            },
            cache_path,
        )
        print(f"[DualVerifier] 验证器均值缓存至 {cache_path}")
        return mu_ecapa, mu_wavlm

    def load_validator_means(self, cache_path: str = "eval/validator_means.pt"):
        """加载已缓存的验证器空间全局均值向量"""
        data = torch.load(cache_path, weights_only=True)
        self.mu_ecapa = data["mu_ecapa"].numpy()
        self.mu_wavlm = data["mu_wavlm"].numpy()
        print(f"[DualVerifier] 成功加载验证器均值: μ_ecapa shape={self.mu_ecapa.shape}, μ_wavlm shape={self.mu_wavlm.shape}")

    def cosine_similarity(
        self,
        v1: np.ndarray,
        v2: np.ndarray,
        mu: Optional[np.ndarray] = None,
        eps: float = 1e-7,
    ) -> float:
        """计算余弦相似度，若传入 mu 则在去均值空间计算"""
        if mu is not None:
            r1 = v1 - mu
            r2 = v2 - mu
            n1 = np.linalg.norm(r1)
            n2 = np.linalg.norm(r2)
            if n1 < eps or n2 < eps:
                return 0.0
            u1 = r1 / n1
            u2 = r2 / n2
            return float(np.dot(u1, u2))
        else:
            n1 = np.linalg.norm(v1)
            n2 = np.linalg.norm(v2)
            if n1 < eps or n2 < eps:
                return 0.0
            return float(np.dot(v1 / n1, v2 / n2))

    def compute_position_metric(
        self,
        v_y: np.ndarray,
        v_a: np.ndarray,
        v_b: np.ndarray,
        mu: Optional[np.ndarray] = None,
        eps: float = 1e-6,
    ) -> Tuple[float, float, float]:
        """计算位置度量 t_hat = cB / (cA + cB)

        Args:
            v_y: 待测母版向量
            v_a: 声源 A 向量
            v_b: 声源 B 向量
            mu: 验证器全局均值向量 (去均值则传入)

        Returns:
            t_hat: [0.0, 1.0] 位置度量
            cos_a: 与 A 的相似度
            cos_b: 与 B 的相似度
        """
        cos_a = max(self.cosine_similarity(v_y, v_a, mu=mu), eps)
        cos_b = max(self.cosine_similarity(v_y, v_b, mu=mu), eps)
        t_hat = cos_b / (cos_a + cos_b)
        return float(t_hat), float(cos_a), float(cos_b)

    def evaluate_voice_sample(
        self,
        y_audio_or_path: Union[str, np.ndarray, torch.Tensor],
        a_features: Tuple[np.ndarray, np.ndarray],
        b_features: Tuple[np.ndarray, np.ndarray],
        sr: Optional[int] = None,
        de_mean: bool = True,
    ) -> Dict[str, float]:
        """综合评估母版样本在两个验证器上的位置与置信度"""
        y_ecapa, y_wavlm = self.extract_features(y_audio_or_path, sr=sr)
        a_ecapa, a_wavlm = a_features
        b_ecapa, b_wavlm = b_features

        mu_e = self.mu_ecapa if de_mean else None
        mu_w = self.mu_wavlm if de_mean else None

        t_ecapa, c_a_e, c_b_e = self.compute_position_metric(y_ecapa, a_ecapa, b_ecapa, mu=mu_e)
        t_wavlm, c_a_w, c_b_w = self.compute_position_metric(y_wavlm, a_wavlm, b_wavlm, mu=mu_w)

        # 检查双验证器一致性
        disagree = abs(t_ecapa - t_wavlm) > 0.25

        return {
            "t_ecapa": t_ecapa,
            "t_wavlm": t_wavlm,
            "t_mean": float(0.5 * (t_ecapa + t_wavlm)),
            "cos_a_ecapa": c_a_e,
            "cos_b_ecapa": c_b_e,
            "cos_a_wavlm": c_a_w,
            "cos_b_wavlm": c_b_w,
            "verifier_disagree": 1.0 if disagree else 0.0,
            "de_mean": 1.0 if de_mean else 0.0,
        }
