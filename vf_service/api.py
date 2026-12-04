"""
vf_service/api.py - VisuForge Voice Fusion Lab 核心 FastAPI 后端服务
1. 具备单 GPU 显存串行锁 (gpu_lock)，确保 Qwen 与 VoxCPM2 在 8GB 显存下互斥安全运行
2. 提供声源管理、母版融合预览、不可变入库、资产查询、Fish 包导出与在线 TTS 6 大核心端点
"""

import hashlib
import json
import os
import shutil
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from vf_backends.listen_pack import generate_listen_pack
from vf_backends.voxcpm_adapter import VoxCPMCliAdapter, wsl_to_win_path
from vf_fusion.calibrate import VoiceCalibrator
from vf_fusion.dsp import apply_praat_pitch_formant
from vf_fusion.fuse import fuse_pair
from vf_fusion.master_text import FULL_MASTER_TEXTS, PROBE_TEXTS
from vf_fusion.preprocess import extract_windowed_embedding, preprocess_audio
from vf_fusion.qwen_engine import QwenFusionEngine
from vf_fusion.score import calculate_all_metrics
from vf_fusion.speaker_space import load_mu, steer_embedding
from vf_fusion.verifiers import DualVerifier
from vf_registry.audit import AuditLogger
from vf_registry.schema import VoiceAsset
from vf_registry.store import ImmutableAssetError, QualityCheckError, VoiceRegistryStore

from .config import (
    BUILTIN_S0_DIR as _CFG_BUILTIN_S0_DIR,
    CALIBRATIONS_DIR as _CFG_CALIBRATIONS_DIR,
    EMBEDDINGS_CACHE_DIR as _CFG_EMBEDDINGS_CACHE_DIR,
    PACKS_DIR as _CFG_PACKS_DIR,
    PREVIEWS_DIR as _CFG_PREVIEWS_DIR,
    REGISTRY_DIR as _CFG_REGISTRY_DIR,
    REPO_ROOT as _CFG_REPO_ROOT,
    SOURCES_DIR as _CFG_SOURCES_DIR,
    TMP_EXCHANGE_DIR as _CFG_TMP_EXCHANGE_DIR,
    UPLOADED_SOURCES_DIR as _CFG_UPLOADED_SOURCES_DIR,
    get_voxcpm2_acoustic_model_path,
    get_voxcpm2_base_model_path,
    get_voxcpm2_cli_path,
    is_voxcpm2_available,
)
from .gpu_lock import get_gpu_lock, gpu_lock

# ---------------------------------------------------------------------------
# 全局数据路径与单例服务初始化
# ---------------------------------------------------------------------------
REPO_ROOT = str(_CFG_REPO_ROOT)
REGISTRY_DIR = str(_CFG_REGISTRY_DIR)
SOURCES_DIR = str(_CFG_SOURCES_DIR)
BUILTIN_S0_DIR = str(_CFG_BUILTIN_S0_DIR)
UPLOADED_SOURCES_DIR = str(_CFG_UPLOADED_SOURCES_DIR)
EMBEDDINGS_CACHE_DIR = str(_CFG_EMBEDDINGS_CACHE_DIR)
PREVIEWS_DIR = str(_CFG_PREVIEWS_DIR)
PACKS_DIR = str(_CFG_PACKS_DIR)
CALIBRATIONS_DIR = str(_CFG_CALIBRATIONS_DIR)
TMP_EXCHANGE_DIR = str(_CFG_TMP_EXCHANGE_DIR)

for p in [UPLOADED_SOURCES_DIR, EMBEDDINGS_CACHE_DIR, PREVIEWS_DIR, PACKS_DIR, TMP_EXCHANGE_DIR]:
    os.makedirs(p, exist_ok=True)

store = VoiceRegistryStore(root_dir=REGISTRY_DIR)
audit = AuditLogger(log_path=os.path.join(REGISTRY_DIR, "audit.jsonl"))
calibrator = VoiceCalibrator(calibrations_dir=CALIBRATIONS_DIR)

_qwen_engine: Optional[QwenFusionEngine] = None
_dual_verifier: Optional[DualVerifier] = None
_voxcpm_adapter: Optional[VoxCPMCliAdapter] = None
_attribute_axes: Optional[Dict[str, torch.Tensor]] = None


def get_qwen_engine() -> QwenFusionEngine:
    global _qwen_engine
    if _qwen_engine is None or not hasattr(_qwen_engine, "tts") or _qwen_engine.tts is None:
        print("[ModelScheduler] 🔄 正在加载/恢复 Qwen3-TTS 至 GPU (cuda:0)...")
        _qwen_engine = QwenFusionEngine()
    return _qwen_engine


def get_dual_verifier() -> DualVerifier:
    global _dual_verifier
    if _dual_verifier is None or not hasattr(_dual_verifier, "ecapa") or _dual_verifier.ecapa is None:
        print("[ModelScheduler] 🔄 正在加载/恢复 DualVerifier 至 GPU/CPU...")
        _dual_verifier = DualVerifier(device="cuda" if torch.cuda.is_available() else "cpu")
    return _dual_verifier


def get_voxcpm_adapter() -> VoxCPMCliAdapter:
    global _voxcpm_adapter
    if _voxcpm_adapter is None:
        _voxcpm_adapter = VoxCPMCliAdapter(
            cli_path=get_voxcpm2_cli_path(),
            base_model_path=get_voxcpm2_base_model_path(),
            acoustic_model_path=get_voxcpm2_acoustic_model_path(),
            exchange_dir=TMP_EXCHANGE_DIR,
            audit_logger=audit,
        )
    return _voxcpm_adapter


def offload_all_models_to_cpu(voice_id: str = "N/A", lang: str = "N/A", mode: str = "reference") -> float:
    """将 Qwen 引擎、DualVerifier 与 Whisper 权重彻底卸载并释放，确保 GPU 显存 100% 归零且 CPU 内存安全回收"""
    global _qwen_engine, _dual_verifier
    if mode == "shutdown":
        print("[ModelScheduler] 🔄 正在安全停机：彻底释放 Qwen3-TTS / 验证器 / Whisper 并回收系统显存与物理内存...")
    else:
        print("[ModelScheduler] 🔄 正在切换至 VoxCPM2 后端：彻底释放 Qwen3-TTS / 验证器 / Whisper 并回收系统显存与物理内存...")
    try:
        from vf_fusion.score import unload_whisper_model
        unload_whisper_model()
    except Exception as we:
        print(f"[ModelScheduler] Whisper 卸载警告: {we}")

    if _qwen_engine is not None:
        try:
            if hasattr(_qwen_engine, "tts") and _qwen_engine.tts is not None:
                del _qwen_engine.tts
                _qwen_engine.tts = None
        except Exception:
            pass
        _qwen_engine = None

    if _dual_verifier is not None:
        try:
            if hasattr(_dual_verifier, "ecapa") and _dual_verifier.ecapa is not None:
                del _dual_verifier.ecapa
                _dual_verifier.ecapa = None
            if hasattr(_dual_verifier, "wavlm_model") and _dual_verifier.wavlm_model is not None:
                del _dual_verifier.wavlm_model
                _dual_verifier.wavlm_model = None
        except Exception:
            pass
        _dual_verifier = None

    import gc
    gc.collect()
    allocated_mb = 0.0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
        allocated_mb = torch.cuda.memory_allocated() / (1024 * 1024)
    if mode == "shutdown":
        print(f"[ModelScheduler] ✅ GPU 显存与 CPU RAM 已彻底释放 (当前 PyTorch 已分配显存: {allocated_mb:.2f} MB)。")
    else:
        print(
            f"[ModelScheduler] ✅ GPU 显存与 CPU RAM 已彻底释放 (当前 PyTorch 已分配显存: {allocated_mb:.2f} MB)，"
            f"开始执行 VoxCPM2 CLI 合成 (voice_id={voice_id}, lang={lang}, mode={mode})..."
        )
    return allocated_mb



def get_attribute_axes() -> Dict[str, torch.Tensor]:
    global _attribute_axes
    if _attribute_axes is None:
        axes_path = os.path.join(CALIBRATIONS_DIR, "attribute_axes.pt")
        if os.path.exists(axes_path):
            try:
                _attribute_axes = torch.load(axes_path, map_location="cpu", weights_only=False)
            except Exception:
                _attribute_axes = {}
        else:
            _attribute_axes = {}
    return _attribute_axes


# ---------------------------------------------------------------------------
# Pydantic 契约定义
# ---------------------------------------------------------------------------
class SourceItem(BaseModel):
    source_id: str
    name: str
    type: str  # "builtin" | "uploaded"
    audio_path: str
    duration_s: float
    sr: int
    snr: float
    f0_median: float
    has_embedding: bool


class SourceWeight(BaseModel):
    source_id: str
    weight: float = Field(..., ge=0.0, le=100.0)


class AttributeSteering(BaseModel):
    pitch: float = Field(default=0.0, ge=-2.0, le=2.0)
    brightness: float = Field(default=0.0, ge=-2.0, le=2.0)
    breathiness: float = Field(default=0.0, ge=-2.0, le=2.0)
    formant: float = Field(default=0.0, ge=-2.0, le=2.0)


class PraatDSPOptions(BaseModel):
    enabled: bool = False
    pitch_semitones: float = Field(default=0.0, ge=-2.5, le=2.5)
    formant_shift: float = Field(default=1.0, ge=0.94, le=1.06)


class FusionPreviewRequest(BaseModel):
    sources: List[SourceWeight]
    calibrated: bool = True
    config: str = "Auto"  # Auto, C1, C2, C3, C4
    residual_boost: float = Field(default=1.15, ge=0.80, le=1.35)
    attribute_steering: Optional[AttributeSteering] = None
    praat_dsp: Optional[PraatDSPOptions] = None
    lang: str = "ja"
    text: Optional[str] = None
    segmented: bool = True
    icl_enabled: bool = True
    num_candidates: int = Field(default=2, ge=1, le=4)
    seed: int = 42


class CandidateInfo(BaseModel):
    candidate_id: str
    stage: str  # "M0" | "M1_ICL"
    audio_path: str
    audio_url: str
    sr: int
    duration_s: float
    metrics: Dict[str, Any]


class FusionPreviewResponse(BaseModel):
    fusion_id: str
    requested_ratio_b: float
    effective_alpha_b: float
    operator_used: str
    candidates: List[CandidateInfo]


class FusionCommitRequest(BaseModel):
    voice_id: str
    candidate_audio_path: str
    master_text: str
    language: str = "ja"
    fusion_profile: Optional[Dict[str, Any]] = None
    notes: Optional[str] = None
    generate_16k_clean_ref: bool = False


class TTSRequest(BaseModel):
    voice_id: str
    backend: str = "voxcpm2"  # "voxcpm2" | "qwen"
    mode: str = "reference"   # "reference" | "ultimate"
    text: str
    language: str = "ja"
    cfg: float = 2.5
    temperature: float = 1.0
    timesteps: int = 10
    seed: int = 42
    style: Optional[str] = None


class TTSResponse(BaseModel):
    audio_path: str
    audio_url: str
    backend: str
    sr: int
    duration_s: float
    rtf: float
    infer_time_s: float
    cli_command: Optional[str] = None


# ---------------------------------------------------------------------------
# FastAPI 实例创建
# ---------------------------------------------------------------------------
app = FastAPI(
    title="VisuForge Voice Fusion Lab API",
    description="零样本多音色融合语音合成管线与不可变声音资产库服务",
    version="4.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态音频映射
app.mount("/static/previews", StaticFiles(directory=PREVIEWS_DIR), name="previews")
app.mount("/static/renders", StaticFiles(directory=TMP_EXCHANGE_DIR), name="renders")


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------
BUILTIN_DESCRIPTIONS = {
    "F1": "少女明亮高音 (295Hz)",
    "F2": "温和治愈女声 (260Hz)",
    "F3": "清澈元气女声 (275Hz)",
    "F4": "知性成熟女声 (220Hz)",
    "F5": "娇俏轻快女声 (285Hz)",
    "F6": "空灵微气女声 (250Hz)",
    "M1": "沉稳低音青年 (120Hz)",
    "M2": "温润磁性男声 (145Hz)",
    "M3": "爽朗阳光少年 (180Hz)",
    "M4": "冷峻磁性青年 (130Hz)",
    "M5": "儒雅亲和男中音 (155Hz)",
    "M6": "厚重威严男低音 (110Hz)",
    "XZ": "多变青年音 (160Hz)",
    "XE": "灵动高音 (290Hz)",
}


def get_probe_text(lang: str) -> str:
    """获取指定语言的标准短句母版文本字符串"""
    item = PROBE_TEXTS.get(lang, PROBE_TEXTS["ja"])
    return item["text"] if isinstance(item, dict) else str(item)


def get_full_master_text(lang: str) -> str:
    """获取指定语言的标准长句母版文本字符串"""
    item = FULL_MASTER_TEXTS.get(lang, FULL_MASTER_TEXTS["ja"])
    return item["text"] if isinstance(item, dict) else str(item)


def _get_source_audio_path(source_id: str) -> Optional[str]:
    # 1. 查找 S0 内置
    s0_cand = os.path.join(BUILTIN_S0_DIR, f"{source_id}_s0.wav")
    if os.path.exists(s0_cand):
        return s0_cand
    for cand in os.listdir(BUILTIN_S0_DIR):
        if cand.startswith(f"{source_id}_") or cand == f"{source_id}.wav":
            return os.path.join(BUILTIN_S0_DIR, cand)
    # 2. 查找已上传
    up_cand = os.path.join(UPLOADED_SOURCES_DIR, f"{source_id}.wav")
    if os.path.exists(up_cand):
        return up_cand
    return None


def _get_or_extract_embedding(source_id: str, audio_path: str, engine: QwenFusionEngine) -> torch.Tensor:
    cache_path = os.path.join(EMBEDDINGS_CACHE_DIR, f"{source_id}_emb.pt")
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    emb, _ = extract_windowed_embedding(audio_path, tts_model=engine.tts)
    torch.save(emb.cpu(), cache_path)
    return emb


# ---------------------------------------------------------------------------
# 端点 1: 列出可用声源
# ---------------------------------------------------------------------------
@app.get("/v1/sources", response_model=List[SourceItem])
def list_sources():
    items = []
    # 1. 内置 S0 声源
    if os.path.exists(BUILTIN_S0_DIR):
        for fname in sorted(os.listdir(BUILTIN_S0_DIR)):
            if not fname.endswith(".wav"):
                continue
            sid = fname.split("_")[0]
            fpath = os.path.join(BUILTIN_S0_DIR, fname)
            w, in_sr = sf.read(fpath)
            dur = len(w) / in_sr
            emb_cached = os.path.exists(os.path.join(EMBEDDINGS_CACHE_DIR, f"{sid}_emb.pt"))
            desc = BUILTIN_DESCRIPTIONS.get(sid, sid)
            items.append(
                SourceItem(
                    source_id=sid,
                    name=f"{sid} - {desc}",
                    type="builtin",
                    audio_path=fpath,
                    duration_s=round(dur, 2),
                    sr=in_sr,
                    snr=35.0,
                    f0_median=220.0,
                    has_embedding=emb_cached,
                )
            )

    # 2. 已上传声源
    if os.path.exists(UPLOADED_SOURCES_DIR):
        for fname in sorted(os.listdir(UPLOADED_SOURCES_DIR)):
            if not fname.endswith(".wav"):
                continue
            sid = os.path.splitext(fname)[0]
            fpath = os.path.join(UPLOADED_SOURCES_DIR, fname)
            w, in_sr = sf.read(fpath)
            dur = len(w) / in_sr
            emb_cached = os.path.exists(os.path.join(EMBEDDINGS_CACHE_DIR, f"{sid}_emb.pt"))
            items.append(
                SourceItem(
                    source_id=sid,
                    name=f"自定义声源 - {sid}",
                    type="uploaded",
                    audio_path=fpath,
                    duration_s=round(dur, 2),
                    sr=in_sr,
                    snr=30.0,
                    f0_median=200.0,
                    has_embedding=emb_cached,
                )
            )

    return items


# ---------------------------------------------------------------------------
# 端点 2: 上传并质检新声源
# ---------------------------------------------------------------------------
@app.post("/v1/sources", response_model=SourceItem)
async def upload_source(
    file: UploadFile = File(...),
    source_id: Optional[str] = Form(None),
    description: Optional[str] = Form(None),
):
    if not source_id:
        source_id = os.path.splitext(file.filename or "uploaded")[0]
    safe_sid = source_id.replace(" ", "_").replace("/", "_")

    out_path = os.path.join(UPLOADED_SOURCES_DIR, f"{safe_sid}.wav")
    temp_path = os.path.join(UPLOADED_SOURCES_DIR, f"temp_{safe_sid}_{file.filename or 'audio'}")
    with open(temp_path, "wb") as f:
        f.write(await file.read())

    try:
        try:
            w, in_sr = sf.read(temp_path)
        except Exception:
            import librosa
            w, in_sr = librosa.load(temp_path, sr=None, mono=False)
        if w.ndim > 1:
            w = np.mean(w, axis=-1)
        sf.write(out_path, w.astype(np.float32), int(in_sr))
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass

    # 质检与提取
    with gpu_lock():
        qc = preprocess_audio(out_path)
        engine = get_qwen_engine()
        emb = _get_or_extract_embedding(safe_sid, out_path, engine)

    audit.log_event(
        action="SOURCE_UPLOADED",
        voice_id=safe_sid,
        details={"path": out_path, "duration_s": qc["duration_s"], "snr": qc["snr"]},
    )

    return SourceItem(
        source_id=safe_sid,
        name=f"自定义声源 - {safe_sid} ({description or '无描述'})",
        type="uploaded",
        audio_path=out_path,
        duration_s=round(qc["duration_s"], 2),
        sr=qc["sr"],
        snr=round(qc["snr"], 1),
        f0_median=round(qc.get("f0_median", 200.0), 1),
        has_embedding=True,
    )


# ---------------------------------------------------------------------------
# 端点 3: 融合候选生成与客观多维评估 (Preview)
# ---------------------------------------------------------------------------
@app.post("/v1/fusions/preview", response_model=FusionPreviewResponse)
def preview_fusion(req: FusionPreviewRequest):
    if len(req.sources) < 2:
        raise HTTPException(status_code=400, detail="At least 2 sources are required for fusion.")

    # 1. 归一化权重并加载 embedding
    total_w = sum(s.weight for s in req.sources)
    if total_w <= 0:
        raise HTTPException(status_code=400, detail="Total weights must be > 0.")
    norm_weights = [s.weight / total_w for s in req.sources]

    src_embs = []
    src_f0s = []
    with gpu_lock():
        engine = get_qwen_engine()
        for s in req.sources:
            p = _get_source_audio_path(s.source_id)
            if not p or not os.path.exists(p):
                raise HTTPException(status_code=404, detail=f"Source audio not found: {s.source_id}")
            e = _get_or_extract_embedding(s.source_id, p, engine)
            src_embs.append(e)
            try:
                qc = preprocess_audio(p)
                src_f0s.append(qc.get("f0_median", 200.0))
            except Exception:
                src_f0s.append(200.0)

    # 2. 算子选择与占比反查
    eff_alpha = norm_weights[1]
    operator = req.config
    if operator == "Auto":
        # 智能路由: F0 差距大(>80Hz)或跨性别 -> C2; 近音高 -> C3
        f0_diff = abs(src_f0s[0] - src_f0s[1])
        operator = "C2" if f0_diff > 80.0 else "C3"

    if req.calibrated and len(req.sources) == 2:
        # 尝试查询校准曲线 (严格按当前声源对查询，无校准文件时绝不跨对借用)
        pair_key = f"{req.sources[0].source_id}_{req.sources[1].source_id}"
        cal_file = os.path.join(CALIBRATIONS_DIR, f"cal_{pair_key}.json")
        if os.path.exists(cal_file):
            try:
                eff_alpha = calibrator.alpha_for_position(pair_key, norm_weights[1])
            except Exception:
                pass

    # 3. 执行核心融合 (使用全局池均值 load_mu()，严禁两源中点)
    mu_val = None
    if operator in ["C3", "C4"]:
        mu_val, _ = load_mu()

    fused_emb = fuse_pair(
        src_embs[0],
        src_embs[1],
        alpha=eff_alpha,
        config=operator,
        mu=mu_val,
        residual_boost=req.residual_boost,
    )

    # 3源融合补充
    if len(req.sources) >= 3 and norm_weights[2] > 0.01:
        fused_emb = fuse_pair(
            fused_emb,
            src_embs[2],
            alpha=norm_weights[2],
            config="C2",
            residual_boost=1.0,
        )

    # 4. 声学属性轴微调 (Attribute Steering)
    steer_desc = {}
    if req.attribute_steering:
        axes = get_attribute_axes()
        st = req.attribute_steering
        for attr_name, val in [
            ("pitch", st.pitch),
            ("brightness", st.brightness),
            ("breathiness", st.breathiness),
            ("formant", st.formant),
        ]:
            if abs(val) > 1e-4 and attr_name in axes:
                d_axis = axes[attr_name]
                fused_emb = steer_embedding(fused_emb, d_axis, beta=val)
                steer_desc[attr_name] = round(val, 2)

    # 日志输出 1: 开始融合
    sources_desc = [s.source_id for s in req.sources]
    print(f"[FusionStudio] 🧬 开始声线融合: 声源={sources_desc}, 算子={operator}, 目标占比B={norm_weights[1]:.3f}, 生效alpha={eff_alpha:.3f}, Boost={req.residual_boost}, 属性轴={steer_desc}")

    # 5. 生成母版候选
    master_text = req.text.strip() if req.text else get_probe_text(req.lang)
    fusion_tag = f"fuse_{int(time.time())}_{req.seed}"
    candidates = []

    with gpu_lock():
        engine = get_qwen_engine()
        verifier = get_dual_verifier()
        try:
            from vf_fusion.score import get_cached_verifier_features, get_whisper_model
            get_whisper_model()
            for s in req.sources:
                sp = _get_source_audio_path(s.source_id)
                if sp and os.path.exists(sp):
                    get_cached_verifier_features(verifier, sp)
        except Exception:
            pass

        for k in range(req.num_candidates):
            cand_seed = req.seed + k * 101

            # 生成 M0 初版
            t0_m0 = time.time()
            print(f"[FusionStudio] 🎙️ 正在生成 Candidate {k+1}/{req.num_candidates} [M0 初版] (lang={req.lang}, 分句={req.segmented}, seed={cand_seed})...")
            if req.segmented:
                m0_wav, sr, segments, meta = engine.generate_segmented(
                    text=master_text,
                    spk_embedding=fused_emb,
                    lang=req.lang,
                    seed=cand_seed,
                )
            else:
                m0_wav, sr, meta = engine.generate(
                    text=master_text,
                    spk_embedding=fused_emb,
                    lang=req.lang,
                    seed=cand_seed,
                )
                segments = [m0_wav]

            # 可选 Praat DSP 物理微调
            if req.praat_dsp and req.praat_dsp.enabled:
                m0_wav = apply_praat_pitch_formant(
                    m0_wav,
                    sr=sr,
                    pitch_semitones=req.praat_dsp.pitch_semitones,
                    formant_shift=req.praat_dsp.formant_shift,
                )

            m0_dur = len(m0_wav) / sr
            t_m0_cost = time.time() - t0_m0
            rtf_m0 = t_m0_cost / m0_dur if m0_dur > 0 else 0.0
            print(f"[FusionStudio] ✅ [M0] 生成完毕 (时长: {m0_dur:.2f}s, 耗时: {t_m0_cost:.2f}s, RTF: {rtf_m0:.2f})")

            # 保存 M0 音频
            m0_filename = f"{fusion_tag}_cand{k+1}_m0.wav"
            m0_path = os.path.join(PREVIEWS_DIR, m0_filename)
            sf.write(m0_path, m0_wav.astype(np.float32), sr)

            # 计算 M0 客观指标
            m0_metrics = calculate_all_metrics(
                master_wav=m0_path,
                master_text=master_text,
                src_a_wav=_get_source_audio_path(req.sources[0].source_id),
                src_b_wav=_get_source_audio_path(req.sources[1].source_id),
                segments=segments,
                lang=req.lang,
                target_ratio_b=norm_weights[1],
                verifier=verifier,
            )

            m0_cost = m0_metrics.get("eval_cost_s", 0.0)
            print(f"[FusionStudio] 📊 Candidate {k+1} M0 评测完毕 (评测耗时: {m0_cost:.2f}s)，t_tilde={m0_metrics.get('t_tilde', 0):.3f}")

            candidates.append(
                CandidateInfo(
                    candidate_id=f"cand_{k+1}_M0",
                    stage="M0",
                    audio_path=m0_path,
                    audio_url=f"/static/previews/{m0_filename}",
                    sr=sr,
                    duration_s=round(len(m0_wav) / sr, 2),
                    metrics=m0_metrics,
                )
            )

            # 若启用自举 ICL (M0 -> M1)
            m1_metrics = None
            if req.icl_enabled:
                t0_m1 = time.time()
                print(f"[FusionStudio] ✨ 正在生成 Candidate {k+1}/{req.num_candidates} [M1 自举ICL提质] (seed={cand_seed})...")
                m1_text = master_text
                m1_wav, m1_sr, m1_meta, _ = engine.generate_bootstrapped_icl(
                    m0_audio=m0_wav,
                    m0_sr=sr,
                    m0_text=master_text,
                    m1_text=m1_text,
                    fused_embedding=fused_emb,
                    lang=req.lang,
                    seed=cand_seed,
                )

                m1_dur = len(m1_wav) / m1_sr
                t_m1_cost = time.time() - t0_m1
                rtf_m1 = t_m1_cost / m1_dur if m1_dur > 0 else 0.0
                print(f"[FusionStudio] ✅ [M1] 生成完毕 (时长: {m1_dur:.2f}s, 耗时: {t_m1_cost:.2f}s, RTF: {rtf_m1:.2f})")

                m1_filename = f"{fusion_tag}_cand{k+1}_m1_icl.wav"
                m1_path = os.path.join(PREVIEWS_DIR, m1_filename)
                sf.write(m1_path, m1_wav.astype(np.float32), m1_sr)

                m1_metrics = calculate_all_metrics(
                    master_wav=m1_path,
                    master_text=m1_text,
                    src_a_wav=_get_source_audio_path(req.sources[0].source_id),
                    src_b_wav=_get_source_audio_path(req.sources[1].source_id),
                    segments=[m1_wav],
                    lang=req.lang,
                    target_ratio_b=norm_weights[1],
                    verifier=verifier,
                )
                m1_cost = m1_metrics.get("eval_cost_s", 0.0)
                print(f"[FusionStudio] 📊 Candidate {k+1} M1 评测完毕 (评测耗时: {m1_cost:.2f}s)，t_tilde={m1_metrics.get('t_tilde', 0):.3f}")

                candidates.append(
                    CandidateInfo(
                        candidate_id=f"cand_{k+1}_M1",
                        stage="M1_ICL",
                        audio_path=m1_path,
                        audio_url=f"/static/previews/{m1_filename}",
                        sr=m1_sr,
                        duration_s=round(len(m1_wav) / m1_sr, 2),
                        metrics=m1_metrics,
                    )
                )

            # 输出评估指标日志
            met = m1_metrics if (req.icl_enabled and m1_metrics) else m0_metrics
            print(
                f"[FusionStudio] 📊 Candidate {k+1} 客观指标评测完成: "
                f"F0={met.get('f0_median', 0):.1f}Hz, t_tilde={met.get('t_tilde', 0):.3f}, "
                f"CER={met.get('cer', 0)*100:.2f}%, M3={met.get('m3_cosine', 0):.4f}, "
                f"M6_max={met.get('m6_max_cosine', 0):.3f}, MOS={met.get('mos_proxy', 0):.2f}"
            )

    return FusionPreviewResponse(
        fusion_id=fusion_tag,
        requested_ratio_b=round(norm_weights[1], 4),
        effective_alpha_b=round(eff_alpha, 4),
        operator_used=operator,
        candidates=candidates,
    )


# ---------------------------------------------------------------------------
# 端点 4: 确认并不可变注册入库 (Commit)
# ---------------------------------------------------------------------------
@app.post("/v1/fusions/commit", response_model=Dict[str, Any])
def commit_fusion(req: FusionCommitRequest):
    if store.exists(req.voice_id, version=1):
        raise HTTPException(
            status_code=400,
            detail=f"ImmutableAssetError: VoiceAsset '{req.voice_id}@v1' already exists. Overwrite forbidden.",
        )

    if not os.path.exists(req.candidate_audio_path):
        raise HTTPException(status_code=404, detail=f"Candidate audio file not found: {req.candidate_audio_path}")

    # 注册不可变资产 (按请求决定是否生成 16k 副本，默认纯 24kHz 原生)
    asset = store.register_voice_asset(
        voice_id=req.voice_id,
        master_audio_path_or_wav=req.candidate_audio_path,
        master_text=req.master_text,
        language=req.language,
        sr=24000,
        version=1,
        voice_type="derived_fusion",
        fusion_profile=req.fusion_profile or {},
        created_by="vf_service",
        extra_metadata={"notes": req.notes or ""},
        generate_16k_ref=req.generate_16k_clean_ref,
    )

    # 自动生成并保存新声源对的校准文件
    fp = req.fusion_profile or {}
    src_a = fp.get("source_a")
    src_b = fp.get("source_b")
    metrics = fp.get("metrics", {})
    t_meas = metrics.get("t_tilde", 0.5)
    eff_a = fp.get("effective_alpha", 0.5)
    if src_a and src_b:
        try:
            calibrator.generate_and_save_calibration(
                src_a=src_a,
                src_b=src_b,
                measured_points=[(eff_a, t_meas)],
                voice_id=req.voice_id,
                operator=fp.get("operator", "C3"),
            )
        except Exception:
            pass

    # 生成 16k/24k 试听包
    pack_dir = generate_listen_pack(
        asset,
        packs_dir=PACKS_DIR,
        registry_dir=REGISTRY_DIR,
    )

    audit.log_event(
        action="VOICE_COMMITTED",
        voice_id=req.voice_id,
        version=1,
        details={
            "sha256": asset.master.sha256,
            "master_dur": asset.master.duration_s,
            "pack_dir": pack_dir,
        },
    )

    return {
        "status": "COMMITTED",
        "voice_id": asset.voice_id,
        "version": asset.version,
        "sha256": asset.master.sha256,
        "language": asset.master.language,
        "duration_s": asset.master.duration_s,
        "reference_audio": asset.backend_profiles.voxcpm2.reference_audio,
        "pack_dir": pack_dir,
    }


# ---------------------------------------------------------------------------
# 端点 5: 查询已注册 Voice 清单与详情
# ---------------------------------------------------------------------------
@app.get("/v1/voices", response_model=List[Dict[str, Any]])
def list_voices():
    return store.list_voice_assets()


@app.get("/v1/voices/{voice_id}", response_model=Dict[str, Any])
def get_voice(voice_id: str, version: int = 1):
    try:
        asset = store.get_voice_asset(voice_id, version=version)
        vdir = store.get_asset_version_dir(voice_id, version=version)
        profile_file = os.path.join(vdir, "fusion_config.json")
        profile = {}
        if os.path.exists(profile_file):
            with open(profile_file, "r", encoding="utf-8") as f:
                profile = json.load(f)
        return {
            "asset": asset.model_dump(),
            "fusion_profile": profile,
            "master_wav_path": os.path.join(vdir, "master.wav"),
            "ref_16k_path": os.path.join(vdir, asset.backend_profiles.voxcpm2.reference_audio),
        }
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Voice '{voice_id}@v{version}' not found.")


# ---------------------------------------------------------------------------
# 端点 6: 导出 Fish S2 Pro 与 VoxCPM2 注册包
# ---------------------------------------------------------------------------
@app.post("/v1/voices/{voice_id}/export_pack", response_model=Dict[str, Any])
def export_voice_pack(voice_id: str, version: int = 1):
    try:
        asset = store.get_voice_asset(voice_id, version=version)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Voice '{voice_id}' not found.")

    vdir = store.get_asset_version_dir(voice_id, version=version)
    safe_vid = voice_id.replace("/", "_")

    # 1. 导出 Fish S2 Pro 注册包
    fish_pack_dir = os.path.join(PACKS_DIR, f"fish_{safe_vid}")
    os.makedirs(fish_pack_dir, exist_ok=True)

    master_src = os.path.join(vdir, "master.wav")
    text_src = os.path.join(vdir, "master_text.txt")

    if os.path.exists(master_src):
        shutil.copy2(master_src, os.path.join(fish_pack_dir, "master.wav"))
    if os.path.exists(text_src):
        shutil.copy2(text_src, os.path.join(fish_pack_dir, "master_text.txt"))

    readme_content = f"""Fish Audio S2 Pro 语音库注册指南 (Voice ID: {voice_id})
======================================================================
1. 启动 Fish Audio GUI 客户端；
2. 进入「语音库管理」，点击「新建自定义音色」；
3. 音色名称填入: {voice_id}
4. 上传参考音频: 选择本文件夹下的 master.wav (24kHz 原生高清母版)
5. 参考音频台词: 复制本文件夹下 master_text.txt 的全部文字并粘贴
6. 点击「保存并注册」，即可在推理界面直接选用该融合音色！

附标准测试台词 (日/中/英):
- [JA] 本日は晴天に恵まれ、穏やかな陽射しが街全体を優しく包み込んでいます。
- [ZH] 这是一个非常平静而美丽的午后，微风轻轻拂过树梢。
- [EN] Reading an inspiring book with a warm cup of tea brings genuine peace of mind.
"""
    with open(os.path.join(fish_pack_dir, "README.txt"), "w", encoding="utf-8") as f:
        f.write(readme_content)

    test_scripts_path = os.path.join(fish_pack_dir, "test_scripts.txt")
    with open(test_scripts_path, "w", encoding="utf-8") as f:
        f.write(
            "JA: 本日は晴天に恵まれ、穏やかな陽射しが街全体を優しく包み込んでいます。\n"
            "ZH: 这是一个非常平静而美丽的午后，微风轻轻拂过树梢。\n"
            "EN: Reading an inspiring book with a warm cup of tea brings genuine peace of mind.\n"
        )

    # 2. 同步刷新 VoxCPM2 试听包
    vox_pack_dir = generate_listen_pack(
        asset,
        packs_dir=PACKS_DIR,
        registry_dir=REGISTRY_DIR,
    )

    audit.log_event(action="PACK_EXPORTED", voice_id=voice_id, details={"fish": fish_pack_dir, "vox": vox_pack_dir})

    return {
        "status": "EXPORTED",
        "voice_id": voice_id,
        "fish_pack_dir": fish_pack_dir,
        "fish_pack_win_path": wsl_to_win_path(fish_pack_dir),
        "voxcpm_pack_dir": vox_pack_dir,
        "voxcpm_pack_win_path": wsl_to_win_path(vox_pack_dir),
        "files": ["master.wav", "master_text.txt", "README.txt", "test_scripts.txt"],
    }


# ---------------------------------------------------------------------------
# 端点 7: 在线 TTS 零样本克隆合成
# ---------------------------------------------------------------------------
@app.post("/v1/tts", response_model=TTSResponse)
def tts_synthesize(req: TTSRequest):
    try:
        asset = store.get_voice_asset(req.voice_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Voice '{req.voice_id}' not found.")

    vdir = store.get_asset_version_dir(req.voice_id, asset.version)
    out_fname = f"tts_{req.voice_id}_{int(time.time())}_{req.seed}.wav"
    out_path = os.path.join(TMP_EXCHANGE_DIR, out_fname)

    t0 = time.time()
    cli_cmd_str = None
    effective_backend = req.backend.lower()
    if effective_backend == "voxcpm2" and not is_voxcpm2_available():
        print(
            "[ModelScheduler] ℹ️ 当前未检测到 VoxCPM2 CLI，已默认回退使用 Qwen3-TTS ICL 后端；"
            "如需启用 48kHz VoxCPM2 请在 .env 配置 VOXCPM2_CLI_PATH"
        )
        effective_backend = "qwen"

    with gpu_lock():
        if effective_backend == "voxcpm2":
            # 显存串行管控: 卸载 Qwen 与 Verifier 到 CPU，确保 8GB GPU 拥有绝对充裕的显存供 voxcpm2-cli 独占
            offload_all_models_to_cpu(voice_id=req.voice_id, lang=req.language, mode=req.mode)

            adapter = get_voxcpm_adapter()
            adapter.register(asset)
            wav, sr, meta = adapter.render(
                voice_id=req.voice_id,
                text=req.text,
                lang=req.language,
                style=req.style,
                mode=req.mode,
                cfg=req.cfg,
                seed=req.seed,
                timesteps=req.timesteps,
                temperature=req.temperature,
                registry_dir=REGISTRY_DIR,
            )
            cli_cmd_str = meta.get("cli_command", "")
            sf.write(out_path, wav.astype(np.float32), sr)
            dur = len(wav) / sr
        elif effective_backend == "qwen":
            engine = get_qwen_engine()
            master_wav_path = os.path.join(vdir, "master.wav")
            print(f"[Qwen3-TTS] 🎙️ 开始零样本 ICL 克隆合成 (voice_id={req.voice_id}, lang={req.language}, ref={os.path.basename(master_wav_path)}, seed={req.seed}, 字数={len(req.text)})...")
            t_qwen = time.time()
            wav, sr, meta = engine.generate_with_voice_asset(
                voice_asset=asset,
                text=req.text,
                lang=req.language,
                seed=req.seed,
                master_wav_path=master_wav_path,
            )
            sf.write(out_path, wav.astype(np.float32), sr)
            dur = len(wav) / sr
            qwen_cost = time.time() - t_qwen
            qwen_rtf = qwen_cost / dur if dur > 0 else 0.0
            print(f"[Qwen3-TTS] ✅ 克隆合成完毕 (耗时: {qwen_cost:.2f}s, 音频时长: {dur:.2f}s, RTF: {qwen_rtf:.3f})")
            cli_cmd_str = f'python -m vf_fusion.qwen_engine --mode icl --voice-id "{req.voice_id}" --ref-audio "{master_wav_path}" --lang "{req.language}" --seed {req.seed} --text "{req.text}"'
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported backend: {req.backend}")

    elapsed = time.time() - t0
    rtf = elapsed / dur if dur > 0 else 0.0

    audit.log_event(
        action="TTS_SYNTHESIS",
        voice_id=req.voice_id,
        details={
            "backend": effective_backend,
            "mode": req.mode,
            "text": req.text,
            "dur": round(dur, 2),
            "rtf": round(rtf, 3),
        },
    )

    return TTSResponse(
        audio_path=out_path,
        audio_url=f"/static/renders/{out_fname}",
        backend=effective_backend,
        sr=sr,
        duration_s=round(dur, 2),
        rtf=round(rtf, 3),
        infer_time_s=round(elapsed, 2),
        cli_command=cli_cmd_str,
    )


# ---------------------------------------------------------------------------
# 端点 8: 查询校准曲线与审计日志
# ---------------------------------------------------------------------------
@app.get("/v1/calibrations")
def get_calibrations():
    curves = {}
    if os.path.exists(CALIBRATIONS_DIR):
        for f in sorted(os.listdir(CALIBRATIONS_DIR)):
            if f.startswith("cal_") and f.endswith(".json"):
                with open(os.path.join(CALIBRATIONS_DIR, f), "r", encoding="utf-8") as fp:
                    try:
                        curves[f] = json.load(fp)
                    except Exception:
                        pass
    return curves


@app.get("/v1/audit_logs")
def get_audit_logs(limit: int = 50):
    log_file = os.path.join(REGISTRY_DIR, "audit.jsonl")
    records = []
    if os.path.exists(log_file):
        with open(log_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
            for line in lines[-limit:]:
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except Exception:
                        pass
    return records


# ---------------------------------------------------------------------------
# 端点 9: 一键安全停机与显存彻底释放
# ---------------------------------------------------------------------------
def _perform_clean_exit() -> None:
    print("[System] ✅ 收到工作台停止指令，所有模型与显存已释放，服务安全退出。", flush=True)
    os._exit(0)


def trigger_graceful_shutdown(source: str = "api", delay_s: float = 0.6) -> Dict[str, Any]:
    """释放全部模型与 GPU 显存，记录审计日志并在延迟后干净退出服务进程。"""
    with gpu_lock():
        allocated_mb = offload_all_models_to_cpu(voice_id="SYSTEM", lang="N/A", mode="shutdown")

    audit.log_event(
        action="system_shutdown",
        voice_id="SYSTEM",
        operator=source,
        details={"allocated_cuda_mb": round(allocated_mb, 2)},
    )

    timer = threading.Timer(delay_s, _perform_clean_exit)
    timer.daemon = True
    timer.start()

    return {
        "status": "shutting_down",
        "message": "🛑 服务已安全停止，所有模型与显存已释放。您现在可以安全关闭此网页标签与终端窗口。",
        "allocated_cuda_mb": round(allocated_mb, 2),
    }


@app.post("/v1/system/shutdown")
def system_shutdown():
    return trigger_graceful_shutdown(source="api")
