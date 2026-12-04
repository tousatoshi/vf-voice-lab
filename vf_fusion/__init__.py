"""
vf_fusion - VisuForge VoiceFusion 说话人向量融合核心模块
"""

from .fuse import lerp, slerp, fuse_pair, fuse_embeddings
from .master_text import (
    PROBE_TEXTS,
    FULL_MASTER_TEXTS,
    estimate_expected_duration,
    calculate_max_new_tokens,
    get_probe_text,
    get_full_master_text,
)
from .speaker_space import (
    load_mu,
    scale_residual,
    compute_space_statistics,
    extract_acoustic_features_parselmouth,
    fit_attribute_axis,
    steer_embedding,
)
from .preprocess import extract_windowed_embedding
from .qwen_engine import QwenFusionEngine
from .verifiers import DualVerifier
from .calibrate import VoiceCalibrator
from .dsp import change_gender
from .score import (
    calculate_cer,
    normalize_and_to_kana,
    calculate_m3_consistency,
    split_audio_by_silence,
    calculate_monotonicity,
    calculate_position_error,
    calculate_anti_duplication_margin,
    calculate_mos_proxy,
    evaluate_bootstrapped_icl,
    check_reference_audio_quality,
)

__all__ = [
    "lerp",
    "slerp",
    "fuse_pair",
    "fuse_embeddings",
    "PROBE_TEXTS",
    "FULL_MASTER_TEXTS",
    "get_probe_text",
    "get_full_master_text",
    "estimate_expected_duration",
    "calculate_max_new_tokens",
    "load_mu",

    "scale_residual",
    "compute_space_statistics",
    "extract_acoustic_features_parselmouth",
    "fit_attribute_axis",
    "steer_embedding",
    "extract_windowed_embedding",
    "QwenFusionEngine",
    "DualVerifier",
    "VoiceCalibrator",
    "change_gender",
    "calculate_cer",
    "normalize_and_to_kana",
    "calculate_m3_consistency",
    "split_audio_by_silence",
    "calculate_monotonicity",
    "calculate_position_error",
    "calculate_anti_duplication_margin",
    "calculate_mos_proxy",
    "evaluate_bootstrapped_icl",
    "check_reference_audio_quality",
]
