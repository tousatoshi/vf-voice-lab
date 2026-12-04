"""
vf_fusion/preprocess.py - 语音预处理与窗口化 Embedding 提取模块
实现 3s 窗口 (1s 步长) 滑窗 embedding 提取、均值聚合与窗口间一致性质量检测
"""

import os
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import soundfile as sf
import torch
import librosa


def extract_windowed_embedding(
    audio_or_path: Union[str, np.ndarray, torch.Tensor],
    sr: Optional[int] = None,
    tts_model=None,
    window_s: float = 3.0,
    step_s: float = 1.0,
    device: str = "cuda:0",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """提取 3s 窗口 (步长 1s) 的均值 embedding

    Args:
        audio_or_path: 音频路径或 numpy 数组
        sr: 采样率 (若传入路径则自动读取)
        tts_model: Qwen3TTSModel 实例
        window_s: 滑窗时长 (秒)，默认 3.0s
        step_s: 步长 (秒)，默认 1.0s
        device: 计算设备

    Returns:
        mean_embedding: (2048,) torch.Tensor
        stats: {
            "num_windows": 窗口数,
            "mean_norm": 平均向量模长,
            "min_inter_window_cos": 窗口间最小余弦相似度,
            "mean_inter_window_cos": 窗口间平均余弦相似度,
            "multi_speaker_suspect": 是否疑似多说话人 (均值 < 0.85)
        }
    """
    if isinstance(audio_or_path, str):
        try:
            wav, in_sr = sf.read(audio_or_path)
        except Exception:
            wav, in_sr = librosa.load(audio_or_path, sr=None, mono=False)
    elif isinstance(audio_or_path, torch.Tensor):
        wav = audio_or_path.detach().cpu().numpy()
        in_sr = sr
    else:
        wav = np.array(audio_or_path)
        in_sr = sr

    if in_sr is None:
        raise ValueError("Must provide sr when audio is numpy array or tensor")

    if wav.ndim > 1:
        # 转为单声道
        wav = np.mean(wav, axis=-1)

    wav = wav.astype(np.float32)

    # Qwen speaker encoder 采样率通常为 24000
    target_sr = getattr(tts_model.model, "speaker_encoder_sample_rate", 24000) if tts_model else 24000
    if in_sr != target_sr:
        wav_resample = librosa.resample(wav, orig_sr=in_sr, target_sr=target_sr)
    else:
        wav_resample = wav

    total_len = len(wav_resample)
    win_len = int(window_s * target_sr)
    step_len = int(step_s * target_sr)

    # 切分窗口
    windows = []
    if total_len <= win_len:
        windows.append(wav_resample)
    else:
        num_steps = max(1, (total_len - win_len) // step_len + 1)
        for i in range(num_steps):
            start = i * step_len
            end = start + win_len
            seg = wav_resample[start:end]
            if len(seg) >= win_len:
                windows.append(seg)

    if not windows:
        windows.append(wav_resample)

    # 提取 embedding
    embs = []
    for seg in windows:
        with torch.no_grad():
            if tts_model is not None:
                # 调 Qwen speaker encoder
                e = tts_model.model.extract_speaker_embedding(audio=seg, sr=target_sr)
                if isinstance(e, torch.Tensor):
                    e = e.squeeze().detach().cpu()
                else:
                    e = torch.from_numpy(e).squeeze()
            else:
                # Mock / Dry run 兼容
                e = torch.randn(2048) * 0.38 + 0.37  # 模长约 17
            embs.append(e.float())

    E = torch.stack(embs)  # (K, 2048)
    mean_emb = torch.mean(E, dim=0)

    # 统计窗口间一致性
    norms = torch.norm(E, dim=-1)
    mean_norm = float(torch.mean(norms).item())

    # 计算窗口间余弦
    U = E / (norms[:, None] + 1e-7)
    cos_matrix = torch.mm(U, U.t())
    K = len(embs)
    if K > 1:
        # 排除对角线
        mask = ~torch.eye(K, dtype=torch.bool)
        off_diag = cos_matrix[mask]
        min_cos = float(torch.min(off_diag).item())
        mean_cos = float(torch.mean(off_diag).item())
    else:
        min_cos = 1.0
        mean_cos = 1.0

    multi_speaker_suspect = mean_cos < 0.85

    stats = {
        "num_windows": float(K),
        "mean_norm": mean_norm,
        "min_inter_window_cos": min_cos,
        "mean_inter_window_cos": mean_cos,
        "multi_speaker_suspect": 1.0 if multi_speaker_suspect else 0.0,
    }

    return mean_emb, stats


_PREPROCESS_CACHE: Dict[str, Dict[str, Any]] = {}


def clear_preprocess_cache() -> None:
    """清空音频预处理 QC 缓存"""
    global _PREPROCESS_CACHE
    _PREPROCESS_CACHE.clear()


def preprocess_audio(audio_or_path: str) -> Dict[str, Any]:
    """对输入音频进行完整质检
    带路径缓存以消除循环中对声源重复提取 F0 的开销
    返回:
        duration_s: float
        sr: int
        snr: float (dB)
        clipping_ratio: float
        f0_median: float (Hz)
    """
    abs_p = None
    if isinstance(audio_or_path, str):
        abs_p = os.path.abspath(audio_or_path)
        if abs_p in _PREPROCESS_CACHE:
            return _PREPROCESS_CACHE[abs_p]

    try:
        w, in_sr = sf.read(audio_or_path)
    except Exception:
        import librosa
        w, in_sr = librosa.load(audio_or_path, sr=None, mono=False)
    if w.ndim > 1:
        w = np.mean(w, axis=-1)
    w = w.astype(np.float32)

    dur = float(len(w) / in_sr)

    # 削波比例 (clipping_ratio)
    clipping_ratio = float(np.mean(np.abs(w) >= 0.999))

    # SNR 估计
    rms_all = float(np.sqrt(np.mean(w ** 2) + 1e-9))
    noise_floor = float(np.percentile(np.abs(w), 10) + 1e-9)
    snr = float(20 * np.log10(rms_all / noise_floor))
    snr = float(np.clip(snr, 5.0, 50.0))

    # 基频 F0 (优先 Parselmouth)
    try:
        import parselmouth
        sound = parselmouth.Sound(audio_or_path)
        pitch = sound.to_pitch(pitch_floor=75.0, pitch_ceiling=600.0)
        f0_arr = pitch.selected_array["frequency"]
        voiced = f0_arr[f0_arr > 0]
        f0_median = float(np.median(voiced)) if len(voiced) > 0 else 200.0
    except Exception:
        f0_median = 200.0

    res = {
        "duration_s": dur,
        "sr": int(in_sr),
        "snr": snr,
        "clipping_ratio": clipping_ratio,
        "f0_median": f0_median,
    }
    if abs_p:
        _PREPROCESS_CACHE[abs_p] = res
    return res
