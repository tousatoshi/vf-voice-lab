"""
vf_registry/schema.py - 语音资产库数据契约
定义 SourceVoice, FusionProfile, VoiceAsset 三大核心 Pydantic 数据契约
"""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field


class ConsentSpec(BaseModel):
    """声源授权与合规规范 (方案 §4.2)"""
    status: Literal["owner_provided", "licensed", "self"] = "self"
    note: str = ""
    allowed_use: List[str] = Field(default_factory=lambda: ["internal", "commercial"])


class QwenEmbeddingMeta(BaseModel):
    """Qwen Speaker Embedding 元数据 (方案 §4.2)"""
    encoder_id: str = "Qwen3-TTS-12Hz-1.7B-Base"
    dim: int = 2048
    window_s: float = 3.0
    n_windows: int = 1
    mean_path: Optional[str] = None
    window_sim_mean: Optional[float] = None


class QualitySpec(BaseModel):
    """客观声学质检指标 (方案 §4.2)"""
    snr_db: float = 0.0
    rms: float = 0.0
    peak: float = 0.0
    clipping: bool = False
    multi_speaker_suspect: bool = False


class SourceVoice(BaseModel):
    """SourceVoice — 基础声源契约 (方案 §4.2)"""
    source_id: str
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    audio_path: str
    audio_sha256: str
    duration_s: float
    language: str = "ja"
    consent: ConsentSpec = Field(default_factory=ConsentSpec)
    qwen_embeddings: QwenEmbeddingMeta = Field(default_factory=QwenEmbeddingMeta)
    verifier_embeddings: Dict[str, str] = Field(default_factory=dict)
    quality: QualitySpec = Field(default_factory=QualitySpec)


class FusionSourceWeight(BaseModel):
    """参与融合的单声源及权重"""
    source_id: str
    weight: float


class FusionProfile(BaseModel):
    """FusionProfile — 融合配方契约 (方案 §4.2, 可审计、可重现)"""
    fusion_id: str
    encoder_id: str = "Qwen3-TTS-12Hz-1.7B-Base"
    sources: List[FusionSourceWeight]
    method: Dict[str, str] = Field(default_factory=lambda: {"space": "centered", "direction": "slerp", "norm": "arith"})
    requested_position: List[float] = Field(default_factory=list)
    effective_alpha: Optional[float] = None
    measured_position: Optional[List[float]] = None
    calibration: Dict[str, Any] = Field(default_factory=dict)
    controls: Dict[str, Any] = Field(default_factory=lambda: {
        "axes": {},
        "dsp": {"enabled": False, "formant_shift_ratio": 1.0, "semitones": 0.0}
    })
    master_text_id: str = "probe_ja_neutral_v1"
    seed: int = 42
    candidates_evaluated: int = 1


class MasterSpec(BaseModel):
    """Canonical 融合母版规约 (方案 §4.4)"""
    wav: str
    sha256: str
    text: str
    language: str = "ja"
    sr: int = 24000
    duration_s: float


class BackendProfileVoxCPM2(BaseModel):
    """VoxCPM2 专属后端参考配置"""
    reference_audio: str
    prompt_text: str
    modes: List[str] = Field(default_factory=lambda: ["reference", "ultimate"])
    default_cfg: float = 2.5
    loudnorm_target: str = "I=-16:TP=-1.5:LRA=11"


class BackendProfileFish(BaseModel):
    """Fish S2 Pro 专属后端参考配置 (Phase F)"""
    reference_audio: str
    reference_text: str


class BackendProfilesSpec(BaseModel):
    """各推理后端适配参考规格"""
    voxcpm2: Optional[BackendProfileVoxCPM2] = None
    fish_s2pro: Optional[BackendProfileFish] = None


class ProvenanceSpec(BaseModel):
    """资产溯源与工具版本"""
    created_by: str = "system"
    tool_version: str = "vf-voice-lab@1.0.0"
    ai_generated: bool = True
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())


class QwenPromptSpec(BaseModel):
    """Qwen 后端 ICL 专属缓存"""
    embedding_path: Optional[str] = None
    ref_code_path: Optional[str] = None
    ref_text: Optional[str] = None


class VoiceAsset(BaseModel):
    """VoiceAsset — 注册出库的核心资产实体"""
    voice_id: str
    version: int = 1
    type: Literal["derived_fusion", "design_source_baseline", "natural_source"] = "derived_fusion"
    master: MasterSpec
    extra_masters: List[Dict[str, Any]] = Field(default_factory=list)
    fusion_id: Optional[str] = None
    fusion_profile: Optional[FusionProfile] = None
    qwen_prompt: Optional[QwenPromptSpec] = None
    backend_profiles: BackendProfilesSpec = Field(default_factory=BackendProfilesSpec)
    provenance: ProvenanceSpec = Field(default_factory=ProvenanceSpec)
    metrics: Dict[str, Any] = Field(default_factory=lambda: {
        "render_consistency": {},
        "cer": 0.0,
        "mos_proxy": 0.0,
    })
