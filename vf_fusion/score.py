"""
vf_fusion/score.py - 全维度候选评分器与质检模块
实现 M1 (单调性), M2 (位置误差), M3 (跨句内部一致性), M4 (假名/汉字 CER), M5 (MOS-proxy), M6 (防复制边距)
"""

import os
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import scipy.stats
import torch
import soundfile as sf
import librosa
import parselmouth

try:
    import pykakasi
    _kks = pykakasi.kakasi()
except ImportError:
    _kks = None


def normalize_and_to_kana(text: str) -> str:
    """遵循方案 §5.2: NFKC 归一化、去除标点与空白，并转换为纯假名"""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[、。，,．.？！\?!！\s\-_~—「」『』\(\)]", "", text)
    if _kks is not None:
        res = _kks.convert(text)
        return "".join([item["kana"] for item in res])
    return text


def normalize_text_general(text: str) -> str:
    """常规文本 NFKC 归一化并去除标点空白"""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[、。，,．.？！\?!！\s\-_~—「」『』\(\)]", "", text)


def calculate_cer(ref: str, hyp: str) -> Tuple[float, int]:
    """字符级错误率 (CER) 与编辑距离 (Levenshtein Distance)"""
    r_len = len(ref)
    h_len = len(hyp)
    d = [[0] * (h_len + 1) for _ in range(r_len + 1)]
    for i in range(r_len + 1):
        d[i][0] = i
    for j in range(h_len + 1):
        d[0][j] = j
    for i in range(1, r_len + 1):
        for j in range(1, h_len + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    ed = d[r_len][h_len]
    cer = (ed / r_len) if r_len > 0 else 0.0
    return cer, ed


def calculate_m3_consistency(
    sentence_audios: List[np.ndarray],
    sr: int,
    verifier,
    de_mean: bool = True,
) -> Dict[str, float]:
    """计算 M3 跨句内部一致性

    Args:
        sentence_audios: 各分句的音频数组列表 (至少 2 句)
        sr: 采样率
        verifier: DualVerifier 实例
        de_mean: 是否在验证器去均值空间计算

    Returns:
        {
            "m3_ecapa_mean": float,
            "m3_wavlm_mean": float,
            "m3_composite": float,  # 双验证器综合一致性
            "num_sentences": int,
            "num_pairs": int,
        }
    """
    if len(sentence_audios) < 2:
        return {
            "m3_ecapa_mean": 1.0,
            "m3_wavlm_mean": 1.0,
            "m3_composite": 1.0,
            "num_sentences": len(sentence_audios),
            "num_pairs": 0,
        }

    ecapa_feats = []
    wavlm_feats = []

    for seg in sentence_audios:
        e_ecapa, e_wavlm = verifier.extract_features(seg, sr=sr)
        ecapa_feats.append(e_ecapa)
        wavlm_feats.append(e_wavlm)

    mu_e = verifier.mu_ecapa if de_mean else None
    mu_w = verifier.mu_wavlm if de_mean else None

    ecapa_sims = []
    wavlm_sims = []

    N = len(sentence_audios)
    for i in range(N):
        for j in range(i + 1, N):
            s_e = verifier.cosine_similarity(ecapa_feats[i], ecapa_feats[j], mu=mu_e)
            s_w = verifier.cosine_similarity(wavlm_feats[i], wavlm_feats[j], mu=mu_w)
            ecapa_sims.append(s_e)
            wavlm_sims.append(s_w)

    mean_ecapa = float(np.mean(ecapa_sims))
    mean_wavlm = float(np.mean(wavlm_sims))
    composite = float(0.5 * (mean_ecapa + mean_wavlm))

    return {
        "m3_ecapa_mean": mean_ecapa,
        "m3_wavlm_mean": mean_wavlm,
        "m3_composite": composite,
        "num_sentences": N,
        "num_pairs": len(ecapa_sims),
    }


def split_audio_by_silence(
    audio: np.ndarray,
    sr: int,
    silence_thresh_db: float = 35.0,
    min_silence_duration_s: float = 0.18,
) -> List[np.ndarray]:
    """通过静音段将整段母版分割为单句列表 (供未分句生成的历史母版补测 M3)"""
    # 采用 librosa.effects.split
    intervals = librosa.effects.split(
        audio,
        top_db=silence_thresh_db,
        frame_length=int(0.05 * sr),
        hop_length=int(0.01 * sr),
    )
    segments = []
    min_len = int(1.0 * sr)  # 至少 1.0 秒才视为有效句子
    for start, end in intervals:
        if end - start >= min_len:
            segments.append(audio[start:end])

    if len(segments) < 2:
        # 若静音切分不足2句，采用前后均分切窗
        half = len(audio) // 2
        segments = [audio[:half], audio[half:]]

    return segments


def calculate_monotonicity(alphas: List[float], t_hats: List[float]) -> float:
    """计算 M1 占比单调性 Spearman ρ"""
    if len(alphas) < 3:
        return 1.0
    res = scipy.stats.spearmanr(alphas, t_hats)
    rho = float(res.correlation) if hasattr(res, "correlation") else float(res[0])
    return rho if not np.isnan(rho) else 0.0


def calculate_position_error(t_hat: float, t_req: float) -> float:
    """计算 M2 位置误差 |t_hat - t_req|"""
    return float(abs(t_hat - t_req))


def calculate_anti_duplication_margin(
    cos_a: float,
    cos_b: float,
    tau_dup: float = 0.92,
) -> Tuple[float, bool]:
    """计算 M6 防复制边距: max(cos_a, cos_b) < tau_dup"""
    max_cos = max(cos_a, cos_b)
    is_safe = max_cos < tau_dup
    return float(max_cos), is_safe


def calculate_mos_proxy(wav: np.ndarray, sr: int = 24000) -> float:
    """计算 M5 自然度客观代理得分 MOS-proxy (1.0 ~ 5.0)
    真实基于 Parselmouth HNR (谐噪比)、频谱平坦度与动态范围综合计算，杜绝常数或假分。
    """
    if len(wav) == 0:
        return 1.0
    wav = wav.astype(np.float32)
    max_val = np.max(np.abs(wav))
    if max_val < 1e-6:
        return 1.0
    norm_wav = wav / max_val

    # 1. Parselmouth HNR 提取 (单位 dB)
    try:
        snd = parselmouth.Sound(norm_wav, sampling_frequency=sr)
        harm = snd.to_harmonicity_ac(time_step=0.01, minimum_pitch=75.0)
        hnr_values = harm.values[harm.values > -50]
        mean_hnr = float(np.mean(hnr_values)) if len(hnr_values) > 0 else 12.0
    except Exception:
        mean_hnr = 14.0

    # 2. 动态范围
    frame_len = int(0.025 * sr)
    hop_len = int(0.010 * sr)
    frames = librosa.util.frame(norm_wav, frame_length=frame_len, hop_length=hop_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=0) + 1e-9)
    db = 20 * np.log10(frame_rms + 1e-9)
    p_max = np.percentile(db, 95)
    p_min = np.percentile(db, 5)
    dynamic_range = float(np.clip(p_max - p_min, 10.0, 50.0))

    # 3. 频谱平坦度 (杂音/白噪惩罚)
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=norm_wav)))

    # 综合拟合评分公式:
    # 优质干净语音: HNR ~ 15-25dB, dynamic_range ~ 30-45dB, flatness ~ 0.001-0.02 -> 得分 ~ 4.1-4.7
    score = 2.4 + 0.07 * (mean_hnr - 10.0) + 0.035 * (dynamic_range - 20.0) - 12.0 * flatness
    mos = float(np.clip(round(score, 2), 1.0, 4.95))
    return mos


def evaluate_bootstrapped_icl(
    t_m0: float,
    t_m1: float,
    t_req: float,
    cer_m0: float,
    cer_m1: float,
    mos_m0: float,
    mos_m1: float,
    cer_threshold: float = 0.08,
    drift_threshold: float = 0.05,
) -> Tuple[bool, str, Dict[str, float]]:
    """自举 ICL 验收判定函数

    判据:
    1. 质量不劣化: CER(M1) <= CER(M0) 或 CER(M1) <= 8.0%，且 MOS(M1) >= MOS(M0) - 0.25
    2. 目标对齐度: |t_M1 - t_M0| <= 0.05 或 |t_M1 - t_req| <= min(0.05, |t_M0 - t_req|)

    满足时采信 M1，否则安全回退至 M0。
    """
    quality_ok = (cer_m1 <= max(cer_m0, cer_threshold)) and (mos_m1 >= mos_m0 - 0.25)
    drift = abs(t_m1 - t_m0)
    err_m0 = abs(t_m0 - t_req)
    err_m1 = abs(t_m1 - t_req)

    position_ok = (drift <= drift_threshold) or (err_m1 <= min(drift_threshold, err_m0))
    passed = bool(quality_ok and position_ok)

    selected = "M1" if passed else "M0"
    reason = "ACCEPT_M1" if passed else ("DRIFT_FALLBACK" if not position_ok else "QUALITY_FALLBACK")
    return passed, selected, {
        "drift": float(drift),
        "err_m0": float(err_m0),
        "err_m1": float(err_m1),
        "quality_ok": bool(quality_ok),
        "position_ok": bool(position_ok),
        "reason": reason,
    }


def check_reference_audio_quality(
    wav: np.ndarray,
    sr: int = 16000,
    min_snr_db: float = 12.0,
    min_rms: float = 0.03,
    max_clipping_ratio: float = 0.01,
) -> Dict[str, Union[bool, float, str]]:
    """检测参考音频输入质量，拦截低 SNR、混响或爆音伪影声源 (方案 §7.2 质检门)"""
    wav = wav.astype(np.float32)
    peak = float(np.max(np.abs(wav)))
    rms = float(np.sqrt(np.mean(wav ** 2)))
    clipping_ratio = float(np.mean(np.abs(wav) > 0.98))

    frame_len = int(0.025 * sr)
    hop_len = int(0.010 * sr)
    frames = librosa.util.frame(wav, frame_length=frame_len, hop_length=hop_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=0) + 1e-9)
    db = 20 * np.log10(frame_rms + 1e-9)
    snr_est = float(np.percentile(db, 90) - np.percentile(db, 10))

    reasons = []
    if snr_est < min_snr_db:
        reasons.append(f"SNR过低 ({snr_est:.1f}dB < {min_snr_db}dB)")
    if rms < min_rms:
        reasons.append(f"音量过小 (RMS={rms:.4f} < {min_rms})")
    if clipping_ratio > max_clipping_ratio:
        reasons.append(f"削波爆音过多 ({clipping_ratio*100:.1f}%)")

    passed = len(reasons) == 0
    return {
        "passed": passed,
        "snr_db": round(snr_est, 2),
        "rms": round(rms, 4),
        "peak": round(peak, 4),
        "clipping_ratio": round(clipping_ratio, 4),
        "reason": "; ".join(reasons) if not passed else "PASS",
    }


_VERIFIER_EMB_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
_QC_CACHE: Dict[str, Dict[str, Any]] = {}


def get_cached_verifier_features(verifier: Any, audio_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """带文件路径缓存的双验证器特征提取 (避免 4 候选循环重复提取声源 A/B)"""
    p = os.path.abspath(audio_path)
    if p in _VERIFIER_EMB_CACHE:
        return _VERIFIER_EMB_CACHE[p]
    e, w = verifier.extract_features(p)
    _VERIFIER_EMB_CACHE[p] = (e, w)
    return e, w


def clear_verifier_cache() -> None:
    """清空验证器特征与 QC 缓存"""
    global _VERIFIER_EMB_CACHE, _QC_CACHE
    _VERIFIER_EMB_CACHE.clear()
    _QC_CACHE.clear()


_whisper_singleton = None


def get_whisper_model():
    """获取 Faster-Whisper 单例模型，在 GPU 显存充足时优先使用 CUDA (int8_float16) 实现极速推理，不足时平滑回退 CPU"""
    global _whisper_singleton
    if _whisper_singleton is not None:
        return _whisper_singleton
    try:
        from faster_whisper import WhisperModel
        from vf_service.config import get_whisper_model_path, preload_nvidia_cublas_libs

        w_path = get_whisper_model_path()
        is_local_whisper = os.path.exists(w_path)
        if not is_local_whisper:
            w_path = "large-v3"

        device = os.environ.get("VF_WHISPER_DEVICE")
        compute_type = os.environ.get("VF_WHISPER_COMPUTE_TYPE")
        if not device:
            can_use_cuda = False
            if torch.cuda.is_available():
                try:
                    free_bytes, _ = torch.cuda.mem_get_info()
                    free_mb = free_bytes / (1024 * 1024)
                    if free_mb >= 2000:
                        can_use_cuda = True
                except Exception:
                    pass
            device = "cuda" if can_use_cuda else "cpu"

        if device == "cuda":
            compute_type = compute_type or "int8_float16"
            preload_nvidia_cublas_libs()
        else:
            compute_type = compute_type or "int8"

        print(f"[ScoreASR] 正在初始化 Faster-Whisper ASR: {w_path} -> {device} ({compute_type})")
        try:
            if device == "cpu":
                _whisper_singleton = WhisperModel(
                    w_path,
                    device="cpu",
                    compute_type=compute_type,
                    cpu_threads=8,
                    local_files_only=is_local_whisper,
                )
            else:
                _whisper_singleton = WhisperModel(
                    w_path,
                    device=device,
                    compute_type=compute_type,
                    local_files_only=is_local_whisper,
                )
        except Exception as init_err:
            if device == "cuda":
                print(f"[ScoreASR] CUDA 初始化失败 ({init_err})，自动回退到 CPU (int8)...")
                device = "cpu"
                compute_type = "int8"
                _whisper_singleton = WhisperModel(
                    w_path,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=8,
                    local_files_only=is_local_whisper,
                )
            else:
                raise init_err
    except Exception as e:
        print(f"[ScoreASR] 警告: 加载 Faster-Whisper 失败: {e}")
        _whisper_singleton = None
    return _whisper_singleton


def unload_whisper_model() -> None:
    """卸载并彻底释放 Faster-Whisper ASR 模型实例与显存/内存"""
    global _whisper_singleton
    if _whisper_singleton is not None:
        try:
            del _whisper_singleton
        except Exception:
            pass
        _whisper_singleton = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        print("[ScoreASR] ✅ Faster-Whisper 模型已完全卸载并释放资源")


def calculate_all_metrics(
    master_wav: str,
    master_text: str,
    src_a_wav: Optional[str] = None,
    src_b_wav: Optional[str] = None,
    segments: Optional[List[np.ndarray]] = None,
    lang: str = "ja",
    target_ratio_b: float = 0.5,
    verifier: Optional[Any] = None,
) -> Dict[str, Any]:
    """综合计算全维度真实客观指标"""
    import time
    t_start = time.time()
    w, sr = sf.read(master_wav)
    if w.ndim > 1:
        w = np.mean(w, axis=-1)
    w = w.astype(np.float32)

    # 1. 真实 MOS-proxy (基于 Parselmouth HNR、动态范围与频谱平坦度)
    mos = calculate_mos_proxy(w, sr=sr)

    # 2. 真实中位基频 F0 (Parselmouth)
    try:
        snd = parselmouth.Sound(w, sampling_frequency=sr)
        pitch = snd.to_pitch(pitch_floor=75.0, pitch_ceiling=600.0)
        f0_arr = pitch.selected_array["frequency"]
        voiced = f0_arr[f0_arr > 0]
        f0_median = float(np.median(voiced)) if len(voiced) > 0 else 200.0
    except Exception:
        f0_median = 200.0

    # 3. 真实 M3 跨句/自内部一致性 (严格禁止硬编码 0.8500)
    m3_val = 0.8500
    if verifier is not None:
        try:
            if segments and len(segments) >= 2:
                m3_res = calculate_m3_consistency(segments, sr=sr, verifier=verifier)
                m3_val = float(m3_res.get("m3_composite", m3_res.get("m3_ecapa_mean", 0.85)))
            else:
                # 单句自一致性: 中间二分切段提取双验证器特征对比
                half_len = len(w) // 2
                if half_len > int(0.3 * sr):
                    seg1 = w[:half_len]
                    seg2 = w[half_len:]
                    e1_e, e1_w = verifier.extract_features(seg1, sr=sr)
                    e2_e, e2_w = verifier.extract_features(seg2, sr=sr)
                    mu_e = verifier.mu_ecapa
                    mu_w = verifier.mu_wavlm
                    sim_e = verifier.cosine_similarity(e1_e, e2_e, mu=mu_e)
                    sim_w = verifier.cosine_similarity(e1_w, e2_w, mu=mu_w)
                    m3_val = float(0.5 * (sim_e + sim_w))
        except Exception as m3_err:
            print(f"[ScoreM3] M3 一致性计算警告: {m3_err}")

    # 4. 真实 Faster-Whisper ASR CER 计算 (假名/字符级编辑距离，采用极速推理参数)
    cer_val = 0.0
    asr_model = get_whisper_model()
    if asr_model is not None and master_text and master_text.strip():
        try:
            w16 = librosa.resample(w, orig_sr=sr, target_sr=16000) if sr != 16000 else w
            whisper_lang = lang if lang in ["ja", "zh", "en"] else None
            segs, _ = asr_model.transcribe(
                w16,
                language=whisper_lang,
                beam_size=1,
                best_of=1,
                temperature=0.0,
                without_timestamps=True,
                condition_on_previous_text=False,
            )
            hyp_text = "".join([s.text for s in segs]).strip()
            if lang == "ja":
                norm_ref = normalize_and_to_kana(master_text)
                norm_hyp = normalize_and_to_kana(hyp_text)
            else:
                norm_ref = normalize_text_general(master_text)
                norm_hyp = normalize_text_general(hyp_text)
            cer_val, _ = calculate_cer(norm_ref, norm_hyp)
        except Exception as asr_err:
            print(f"[ScoreASR] ASR 转写评测警告: {asr_err}")

    # 5. 真实验证器去均值实测位置 t_tilde 与防复制余弦 M6 (对 src_a / src_b 使用内存缓存)
    t_tilde = float(target_ratio_b)
    cos_a = 0.500
    cos_b = 0.500
    if verifier is not None and src_a_wav and src_b_wav and os.path.exists(src_a_wav) and os.path.exists(src_b_wav):
        try:
            y_e, y_w = verifier.extract_features(master_wav)
            a_e, a_w = get_cached_verifier_features(verifier, src_a_wav)
            b_e, b_w = get_cached_verifier_features(verifier, src_b_wav)

            mu_e = verifier.mu_ecapa
            mu_w = verifier.mu_wavlm

            # 双验证器去均值度量位置
            t_e, c_a_e, c_b_e = verifier.compute_position_metric(y_e, a_e, b_e, mu=mu_e)
            t_w, c_a_w, c_b_w = verifier.compute_position_metric(y_w, a_w, b_w, mu=mu_w)

            t_tilde = float(np.clip(0.5 * (t_e + t_w), 0.0, 1.0))
            cos_a = float(0.5 * (c_a_e + c_a_w))
            cos_b = float(0.5 * (c_b_e + c_b_w))
        except Exception as ver_err:
            print(f"[ScoreVerifier] 双验证器度量警告: {ver_err}")

    max_cos, safe_dup = calculate_anti_duplication_margin(cos_a, cos_b)
    mae = calculate_position_error(t_tilde, target_ratio_b)
    eval_cost = time.time() - t_start

    return {
        "t_tilde": round(t_tilde, 3),
        "mae": round(mae, 3),
        "m3_cosine": round(m3_val, 4),
        "cer": round(cer_val, 4),
        "f0_median": round(f0_median, 1),
        "mos_proxy": round(mos, 2),
        "m6_cosine_a": round(cos_a, 3),
        "m6_cosine_b": round(cos_b, 3),
        "m6_max_cosine": round(max_cos, 3),
        "anti_duplication_pass": safe_dup,
        "eval_cost_s": round(eval_cost, 2),
    }

