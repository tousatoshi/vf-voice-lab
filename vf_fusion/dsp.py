"""
vf_fusion/dsp.py - Praat 确定性声学变换兜底模块
1. 优先级准则: 4 个声学属性轴 (pitch, brightness, breathiness, formant) 为 Qwen 空间一级编辑手段；
   本模块严格作为确定性拉开的保底机制 (默认处于关闭状态 enabled=False)；
2. 前置 80 Hz 高通滤波，彻底滤除次谐波与超低频声码器底噪伪影；
3. 动态自适应 Praat 搜索区间:
   - 初始中位 F0 >= 180 Hz (女声/少女声): pitch_floor=150.0, pitch_ceiling=600.0
   - 初始中位 F0 < 180 Hz (男声): pitch_floor=75.0, pitch_ceiling=350.0
4. 收窄安全护栏: 半音 ±2.5 st、共振峰比 0.94 ~ 1.06 (杜绝蜂鸣金属感)。
"""

import os
from typing import Dict, Optional, Tuple, Union
import numpy as np
import soundfile as sf
import scipy.signal
import parselmouth
from parselmouth.praat import call


# 收窄后的安全护栏
MIN_FORMANT_SHIFT = 0.94
MAX_FORMANT_SHIFT = 1.06
MIN_SEMITONE_SHIFT = -2.5
MAX_SEMITONE_SHIFT = 2.5


def highpass_filter(wav: np.ndarray, sr: int, cutoff: float = 80.0) -> np.ndarray:
    """前置 80Hz 4阶 Butterworth 高通滤波，滤除超低频次谐波底噪"""
    if len(wav) == 0:
        return wav
    sos = scipy.signal.butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    filtered = scipy.signal.sosfilt(sos, wav)
    return filtered.astype(np.float32)


def change_gender(
    audio_or_path: Union[str, np.ndarray],
    sr: Optional[int] = None,
    formant_shift_ratio: float = 1.0,
    semitones: float = 0.0,
    pitch_range_factor: float = 1.0,
    duration_factor: float = 1.0,
    min_pitch: Optional[float] = None,
    max_pitch: Optional[float] = None,
    apply_highpass: bool = True,
) -> Tuple[np.ndarray, int, Dict[str, float]]:
    """确定性音色与共振峰微调算子 (基于 Praat Change gender)

    Args:
        audio_or_path: 音频路径或一维 numpy 数组
        sr: 采样率 (若传入 numpy 则必填)
        formant_shift_ratio: 共振峰移动比例 (安全护栏 [0.94, 1.06])
        semitones: 音高中位半音偏移 (安全护栏 [-2.5, +2.5] st)
        pitch_range_factor: 音高起伏跨度伸缩比例 [0.8, 1.2]
        duration_factor: 语速时长伸缩比例，默认 1.0 不变
        min_pitch: 自定义 F0 下限，若为 None 则根据初始 F0 动态判定
        max_pitch: 自定义 F0 上限，若为 None 则根据初始 F0 动态判定
        apply_highpass: 是否前置 80Hz 高通滤波

    Returns:
        transformed_audio: 变换后的 float32 音频数据
        sr: 采样率
        meta: 实际应用的 DSP 控制参数元数据
    """
    # 1. 加载音频并提取单声道浮点数据
    if isinstance(audio_or_path, str):
        if not os.path.exists(audio_or_path):
            raise FileNotFoundError(f"Audio file not found: {audio_or_path}")
        wav, in_sr = sf.read(audio_or_path)
        out_sr = int(in_sr)
    else:
        if sr is None:
            raise ValueError("sr must be provided when audio is numpy array")
        wav = np.array(audio_or_path, dtype=np.float32)
        out_sr = int(sr)

    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1)
    wav = wav.astype(np.float32)

    # 2. 前置 80Hz 高通滤波消除超低频蜂鸣诱因
    if apply_highpass:
        wav = highpass_filter(wav, out_sr, cutoff=80.0)

    sound = parselmouth.Sound(wav, sampling_frequency=out_sr)

    # 3. 护栏收窄与约束保护
    clamped_formant_ratio = float(np.clip(formant_shift_ratio, MIN_FORMANT_SHIFT, MAX_FORMANT_SHIFT))
    clamped_semitones = float(np.clip(semitones, MIN_SEMITONE_SHIFT, MAX_SEMITONE_SHIFT))
    clamped_pitch_range = float(np.clip(pitch_range_factor, 0.8, 1.2))
    clamped_duration = float(np.clip(duration_factor, 0.8, 1.2))

    # 4. 动态初测原音频中位 F0 (先以宽范围 60~600Hz 测中位数)
    pitch_obj_init = sound.to_pitch(time_step=0.01, pitch_floor=60.0, pitch_ceiling=600.0)
    f0_values = pitch_obj_init.selected_array["frequency"]
    f0_voiced = f0_values[f0_values > 0]
    orig_pitch_median = float(np.median(f0_voiced)) if len(f0_voiced) > 0 else 200.0

    # 5. 动态设置 Praat Change gender 搜索范围
    if min_pitch is not None and max_pitch is not None:
        actual_min_pitch = float(min_pitch)
        actual_max_pitch = float(max_pitch)
    else:
        if orig_pitch_median >= 180.0:
            # 女声 / 高音少年声: 设底限 150Hz，杜绝把 75~140Hz 底噪判为脉冲
            actual_min_pitch = 150.0
            actual_max_pitch = 600.0
        else:
            # 男声
            actual_min_pitch = 75.0
            actual_max_pitch = 350.0

    # 6. 计算目标音高中位数
    if abs(clamped_semitones) > 1e-4:
        new_pitch_median = orig_pitch_median * (2.0 ** (clamped_semitones / 12.0))
    else:
        new_pitch_median = 0.0

    # 7. 调用 Praat "Change gender"
    transformed_sound = call(
        sound,
        "Change gender",
        actual_min_pitch,
        actual_max_pitch,
        clamped_formant_ratio,
        float(new_pitch_median),
        clamped_pitch_range,
        clamped_duration,
    )

    transformed_wav = transformed_sound.values.squeeze().astype(np.float32)

    # 8. 峰值安全归一化 (防爆音)
    peak = float(np.max(np.abs(transformed_wav)))
    if peak > 0.95:
        transformed_wav = transformed_wav * (0.95 / peak)

    meta = {
        "orig_pitch_median": float(orig_pitch_median),
        "actual_min_pitch": float(actual_min_pitch),
        "actual_max_pitch": float(actual_max_pitch),
        "formant_shift_ratio": float(clamped_formant_ratio),
        "semitones": float(clamped_semitones),
        "new_pitch_median": float(new_pitch_median) if new_pitch_median > 0 else float(orig_pitch_median),
        "pitch_range_factor": float(clamped_pitch_range),
        "duration_factor": float(clamped_duration),
        "highpass_applied": bool(apply_highpass),
    }

    return transformed_wav, int(out_sr), meta


def apply_praat_pitch_formant(
    wav: np.ndarray,
    sr: int,
    pitch_semitones: float = 0.0,
    formant_shift: float = 1.0,
) -> np.ndarray:
    """包装 change_gender 返回处理后的波形 numpy 数组"""
    out_w, _, _ = change_gender(
        wav,
        sr=sr,
        formant_shift_ratio=formant_shift,
        semitones=pitch_semitones,
    )
    return out_w
