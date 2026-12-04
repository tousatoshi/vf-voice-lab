"""
vf_service/workbench.py - VisuForge Voice Fusion Lab Gradio 交互式全功能工作台
构建直观、美观、响应迅速的 4 大核心 Tab:
Tab 1 — 🧬 声线融合与母版炼金台（Voice Fusion Studio）
Tab 2 — 🎙️ 零样本克隆试合成剧场（Live TTS Playground）
Tab 3 — 📦 资产库管理与 Fish S2 Pro 导出中心（Voice Registry & Export）
Tab 4 — 📈 校准曲线与系统审计白盒视图（Calibration & Audit Logs）
"""

import json
import os
import re
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
import soundfile as sf
import torch

from vf_backends.listen_pack import generate_listen_pack
from vf_backends.voxcpm_adapter import VoxCPMCliAdapter, wsl_to_win_path
from vf_fusion.calibrate import VoiceCalibrator
from vf_fusion.dsp import apply_praat_pitch_formant
from vf_fusion.fuse import fuse_pair
from vf_fusion.master_text import FULL_MASTER_TEXTS, PROBE_TEXTS, get_full_master_text, get_probe_text
from vf_fusion.preprocess import extract_windowed_embedding, preprocess_audio
from vf_fusion.qwen_engine import QwenFusionEngine
from vf_fusion.score import calculate_all_metrics
from vf_fusion.speaker_space import steer_embedding, load_mu
from vf_fusion.verifiers import DualVerifier
from vf_registry.audit import AuditLogger
from vf_registry.store import VoiceRegistryStore

from .api import (
    BUILTIN_DESCRIPTIONS,
    BUILTIN_S0_DIR,
    CALIBRATIONS_DIR,
    PACKS_DIR,
    PREVIEWS_DIR,
    REGISTRY_DIR,
    TMP_EXCHANGE_DIR,
    UPLOADED_SOURCES_DIR,
    _get_or_extract_embedding,
    _get_source_audio_path,
    audit,
    calibrator,
    get_attribute_axes,
    get_dual_verifier,
    get_qwen_engine,
    get_voxcpm_adapter,
    offload_all_models_to_cpu,
    get_probe_text,
    get_full_master_text,
    store,
    trigger_graceful_shutdown,
)
from .config import is_voxcpm2_available
from .gpu_lock import gpu_lock


def get_available_sources_list() -> List[Tuple[str, str]]:
    """获取所有可用声源列表 [(显示名, source_id)]"""
    choices = []
    # 1. 内置声源
    if os.path.exists(BUILTIN_S0_DIR):
        for fname in sorted(os.listdir(BUILTIN_S0_DIR)):
            if fname.endswith(".wav"):
                sid = fname.split("_")[0]
                desc = BUILTIN_DESCRIPTIONS.get(sid, sid)
                choices.append((f"内置: {sid} — {desc}", sid))
    # 2. 上传声源
    if os.path.exists(UPLOADED_SOURCES_DIR):
        for fname in sorted(os.listdir(UPLOADED_SOURCES_DIR)):
            if fname.endswith(".wav"):
                sid = os.path.splitext(fname)[0]
                choices.append((f"自定义: {sid}", sid))
    return choices


def get_registered_voices_list() -> List[str]:
    """获取已注册的 voice_id 列表"""
    assets = store.list_voice_assets()
    return [a["voice_id"] for a in assets]


# ---------------------------------------------------------------------------
# Gradio 界面构建
# ---------------------------------------------------------------------------
WORKBENCH_CSS = """
.gradio-container {
    max-width: 100% !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 16px 28px !important;
    box-sizing: border-box !important;
}
.header-box {
    background: linear-gradient(135deg, #1e293b, #0f172a) !important;
    color: #f8fafc !important;
    --body-text-color: #f8fafc !important;
    --heading-text-color: #ffffff !important;
    --color-text: #f8fafc !important;
    padding: 20px 24px !important;
    border-radius: 12px !important;
    margin-bottom: 20px !important;
    width: 100% !important;
}
.header-box *,
.header-box h1,
.header-box h2,
.header-box h3,
.header-box p,
.header-box strong,
.header-box span,
.header-box .prose,
.header-box .prose * {
    color: #f8fafc !important;
}
.header-box .vf-header-subtitle,
.header-box .vf-header-subtitle * {
    color: #cbd5e1 !important;
}
.vf-shutdown-panel {
    display: flex !important;
    flex-direction: column !important;
    align-items: flex-end !important;
    justify-content: center !important;
    gap: 8px !important;
}
#vf-shutdown-btn {
    background: #dc2626 !important;
    border: 1px solid #ef4444 !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    min-width: 220px !important;
}
#vf-shutdown-btn:hover:not(:disabled) {
    background: #b91c1c !important;
}
.vf-shutdown-status,
.vf-shutdown-status * {
    color: #fde68a !important;
    font-size: 0.9rem !important;
    line-height: 1.4 !important;
    text-align: right !important;
}
.metric-card {
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 12px;
    background: #0f172a;
    color: #f8fafc;
    margin-top: 10px;
}
.tabs {
    width: 100% !important;
}
.tabitem {
    width: 100% !important;
}
"""


def build_workbench() -> gr.Blocks:
    sources_choices = get_available_sources_list()
    default_src_a = "F1" if any(s[1] == "F1" for s in sources_choices) else (sources_choices[0][1] if sources_choices else "")
    default_src_b = "F2" if any(s[1] == "F2" for s in sources_choices) else (sources_choices[1][1] if len(sources_choices) > 1 else "")

    with gr.Blocks(title="VisuForge Voice Fusion Lab", fill_width=True) as demo:
        gr.HTML(f"<style>{WORKBENCH_CSS}</style>")
        with gr.Row(elem_classes=["header-box"]):
            with gr.Column(scale=8, min_width=420):
                gr.HTML(
                    """
                    <div style="width:100%; color:#f8fafc !important;">
                      <h1 style="margin:0 0 6px 0; font-size:1.75rem; font-weight:700; line-height:1.3; color:#ffffff !important;">
                        🧬 VisuForge Voice Fusion Lab — 全功能声线融合工作台
                      </h1>
                      <p class="vf-header-subtitle" style="margin:0; font-size:0.95rem; font-weight:600; line-height:1.5; color:#cbd5e1 !important;">
                        零样本多音色融合与可控声音资产工作台
                      </p>
                    </div>
                    """
                )
            with gr.Column(scale=4, min_width=280, elem_classes=["vf-shutdown-panel"]):
                btn_shutdown = gr.Button(
                    "🛑 停止服务并释放显存",
                    variant="stop",
                    elem_id="vf-shutdown-btn",
                )
                shutdown_status = gr.HTML(
                    value="",
                    visible=False,
                    elem_classes=["vf-shutdown-status"],
                )

        def begin_shutdown_ui():
            return (
                gr.update(
                    value='<div class="vf-shutdown-status">⏳ 正在卸载模型并释放显存，请稍候...</div>',
                    visible=True,
                ),
                gr.update(interactive=False),
            )

        def complete_shutdown_ui():
            res = trigger_graceful_shutdown(source="workbench")
            msg = res.get(
                "message",
                "🛑 服务已安全停止，所有模型与显存已释放。您现在可以安全关闭此网页标签与终端窗口。",
            )
            return (
                gr.update(
                    value=f'<div class="vf-shutdown-status" style="color:#86efac !important;">{msg}</div>',
                    visible=True,
                ),
                gr.update(interactive=False),
            )

        btn_shutdown.click(
            begin_shutdown_ui,
            outputs=[shutdown_status, btn_shutdown],
            queue=False,
        ).then(
            complete_shutdown_ui,
            outputs=[shutdown_status, btn_shutdown],
        )

        # -------------------------------------------------------------------
        # Tab 1: 声线融合与母版炼金台
        # -------------------------------------------------------------------
        with gr.Tab("🧬 Tab 1 — 声线融合与母版工作台 (Voice Fusion Studio)"):
            with gr.Row():
                # 左侧参数区
                with gr.Column(scale=5):
                    gr.Markdown("### 1. 声源选择与占比设置")
                    with gr.Row():
                        src_a = gr.Dropdown(
                            choices=sources_choices,
                            value=default_src_a,
                            label="声源 A (主要声源)",
                            scale=5,
                        )
                        src_b = gr.Dropdown(
                            choices=sources_choices,
                            value=default_src_b,
                            label="声源 B (融合声源)",
                            scale=5,
                        )

                    enable_src_c = gr.Checkbox(label="启用第三声源 C", value=False)
                    src_c = gr.Dropdown(
                        choices=[("（不使用）", "")] + sources_choices,
                        value="",
                        label="声源 C (可选)",
                        visible=False,
                    )

                    with gr.Row():
                        weight_a = gr.Slider(minimum=0, maximum=100, value=50, step=1, label="声源 A 占比 (%)", info="声源融合比例，三者加和将自动归一化")
                        weight_b = gr.Slider(minimum=0, maximum=100, value=50, step=1, label="声源 B 占比 (%)", info="声源融合比例，三者加和将自动归一化")
                        weight_c = gr.Slider(minimum=0, maximum=100, value=0, step=1, label="声源 C 占比 (%)", visible=False, info="声源融合比例，三者加和将自动归一化")

                    with gr.Accordion("📂 本地自定义声源上传与质检入库", open=False):
                        upload_file = gr.Audio(type="filepath", label="上传 WAV / MP3 音频文件")
                        custom_sid_input = gr.Textbox(label="自定义声源 ID (字母/数字)", placeholder="my_custom_v1")
                        btn_upload_src = gr.Button("📤 质检并导入声源池")
                        upload_status = gr.Markdown("")

                    gr.Markdown("### 2. 融合算法与算子策略")
                    with gr.Row():
                        use_calibrated = gr.Checkbox(
                            label="启用等渗校准映射 (Calibrated Mode)",
                            value=True,
                            info="若存在声源对校准曲线，自动反查最优 alpha* 修正非线性漂移",
                        )
                        config_op = gr.Dropdown(
                            choices=[
                                "Auto (智能路由: 近音高 C3 / 远音高 C2)",
                                "C3 (去均值 + Lerp + 残差恢复)",
                                "C2 (Raw + Slerp + 模长恢复)",
                                "C4 (去均值 + Slerp)",
                                "C1 (Raw + Lerp)",
                            ],
                            value="Auto (智能路由: 近音高 C3 / 远音高 C2)",
                            label="融合算子配置 (Config)",
                            info="融合数学算子。默认 Auto 智能路由；C3 适用音高相近声源；C2 适用跨音域融合",
                        )
                    residual_boost = gr.Slider(
                        minimum=0.80,
                        maximum=1.35,
                        value=1.15,
                        step=0.05,
                        label="残差特征强化系数 (Residual Boost s)",
                        info="残差高频泛音增益。范围 0.8~1.35，默认 1.15，控制去均值空间（C3/C4）中说话人独特个性的浓度。调高(1.15~1.25)会使声线特色更鲜明、高频泛音更饱满；调低(0.8~1.0)则音色更柔和中性，过高(>1.30)可能产生轻微毛刺",
                    )

                    with gr.Accordion("🎛️ 声学属性轴微调 (Attribute Steering)", open=False):
                        gr.Markdown("*基于 14 声源正交投影轴对说话人向量进行微调*")
                        with gr.Row():
                            steer_pitch = gr.Slider(-2.0, 2.0, value=0.0, step=0.1, label="音高轴 (Pitch)", info="说话人基频轴偏移量，调高(+)声音更清脆高亢；调低(-)声音更低沉稳重")
                            steer_bright = gr.Slider(-2.0, 2.0, value=0.0, step=0.1, label="明亮度轴 (Brightness)", info="音色明暗色彩微调，调高(+)声音更明亮通透、富有穿透力；调低(-)声音更温润柔和、暗雅")
                        with gr.Row():
                            steer_breath = gr.Slider(-2.0, 2.0, value=0.0, step=0.1, label="气声度轴 (Breathiness)", info="气声成分增益，调高(+)声音更干净扎实；调低(-)气声与呼吸感更浓、更贴耳轻柔")
                            steer_formant = gr.Slider(-2.0, 2.0, value=0.0, step=0.1, label="共振峰轴 (Formant)", info="共振峰尺度微调，调高(+)声道变短，音色更娇小稚嫩；调低(-)声道变长，音色更成熟浑厚")

                    with gr.Accordion("⚙️ Praat DSP 物理变调兜底 (默认关闭)", open=False):
                        praat_enabled = gr.Checkbox(label="启用 Praat DSP 物理微调", value=False, info="启用 Praat 物理变调与共振峰拉伸作为二次微调（默认关闭）")
                        with gr.Row():
                            praat_pitch = gr.Slider(-2.5, 2.5, value=0.0, step=0.1, label="半音偏移 (Semitones)", info="后处理物理变调。调高(+)每半音基频上升约5.9%（偏高亢）；调低(-)音高下沉。建议优先使用上方【声学属性轴】，此项默认关")
                            praat_formant = gr.Slider(0.94, 1.06, value=1.0, step=0.01, label="共振峰偏移比", info="后处理声道缩放。调高(>1.0)音色偏幼态/甜美；调低(<1.0)音色偏成熟/低沉。幅度过大易产生电音感")

                    gr.Markdown("### 3. 母版生成与自举 ICL 选项")
                    with gr.Row():
                        master_lang = gr.Radio(choices=["ja", "zh", "en"], value="ja", label="母版语言")
                        enable_icl = gr.Checkbox(label="启用自举 ICL 提质 (M0 → M1)", value=True, info="推荐开启，显著提升自然度")
                        enable_segmented = gr.Checkbox(label="长文本分句+250ms静音拼接", value=True, info="长句自动分句合成并以 250ms 静音拼接，避免单次超长推理显存抖动")

                    master_text_mode = gr.Radio(
                        choices=["标准短句探针 (推荐)", "标准长句母版", "自定义台词"],
                        value="标准短句探针 (推荐)",
                        label="母版台词模式",
                    )
                    custom_master_text = gr.Textbox(
                        label="母版合成文本",
                        value=get_probe_text("ja"),
                        lines=2,
                    )

                    with gr.Row():
                        num_cand = gr.Slider(1, 4, value=2, step=1, label="生成候选数 K")
                        rand_seed = gr.Number(value=42, label="随机种子 Seed", precision=0)

                    btn_generate = gr.Button("🚀 生成融合母版候选", variant="primary", size="lg")

                # 右侧试听与评估区
                with gr.Column(scale=7):
                    gr.Markdown("### 4. 融合候选音频对比与客观评分")
                    preview_info = gr.Markdown("点击左侧「生成融合母版候选」开始试听...")

                    # 候选 1 双轨对比
                    gr.Markdown("#### 候选 1 (Candidate 1)")
                    with gr.Row():
                        cand1_m0_audio = gr.Audio(label="候选 1 — 初版 M0 (x-vector)", type="filepath")
                        cand1_m1_audio = gr.Audio(label="候选 1 — 自举 ICL 提质版 M1", type="filepath")
                    cand1_metrics_md = gr.Markdown("")

                    # 候选 2 双轨对比
                    gr.Markdown("#### 候选 2 (Candidate 2)")
                    with gr.Row():
                        cand2_m0_audio = gr.Audio(label="候选 2 — 初版 M0 (x-vector)", type="filepath")
                        cand2_m1_audio = gr.Audio(label="候选 2 — 自举 ICL 提质版 M1", type="filepath")
                    cand2_metrics_md = gr.Markdown("")

                    gr.Markdown("### 5. 确认并注册为不可变资产 (Voice Asset Commit)")
                    with gr.Group():
                        with gr.Row():
                            commit_cand_choice = gr.Dropdown(
                                choices=["Candidate 1 - M1 (ICL 提质版)", "Candidate 1 - M0 (初版)", "Candidate 2 - M1 (ICL 提质版)", "Candidate 2 - M0 (初版)"],
                                value="Candidate 1 - M1 (ICL 提质版)",
                                label="选定入库候选",
                                scale=6,
                            )
                            commit_voice_id = gr.Textbox(
                                label="自定义 Voice ID",
                                placeholder="如 vf_fusion_my_custom",
                                scale=6,
                            )
                        commit_notes = gr.Textbox(label="声线特性描述 / 备注", placeholder="如: 少女与治愈声融合，明亮且温和")
                        commit_16k_clean = gr.Checkbox(
                            label="生成 16kHz 参考副本（可选，仅用于旧版兼容或消除高频底噪）",
                            value=False,
                            info="默认不勾选。保持原生 24kHz 无损母版作为推理参考，音质通透；若后端出现高频刺耳噪音再尝试勾选。",
                        )
                        btn_commit = gr.Button("💾 确认并注册入库 (Commit Voice Asset)", variant="primary")
                        commit_status = gr.Markdown("")

            # 联动逻辑
            def handle_upload_source(audio_in, sid_in, cur_a, cur_b, cur_c):
                if not audio_in:
                    return (
                        "❌ **上传失败**：未检测到上传的音频文件，请先选择或拖拽音频文件！",
                        gr.update(),
                        gr.update(),
                        gr.update(),
                    )

                # 1. 解析音频路径 (兼容 filepath 格式: str, dict, tuple)
                if isinstance(audio_in, str):
                    src_path = audio_in
                elif isinstance(audio_in, dict) and "path" in audio_in:
                    src_path = audio_in["path"]
                elif isinstance(audio_in, tuple) and len(audio_in) == 2:
                    in_sr, in_data = audio_in
                    src_path = os.path.join(UPLOADED_SOURCES_DIR, f"temp_upload_{int(time.time())}.wav")
                    sf.write(src_path, in_data, in_sr)
                else:
                    return (
                        f"❌ **上传失败**：无法解析的音频数据类型 `{type(audio_in)}`",
                        gr.update(),
                        gr.update(),
                        gr.update(),
                    )

                if not os.path.exists(src_path):
                    return (
                        f"❌ **上传失败**：音频临时文件 `{src_path}` 不存在或已被清理！",
                        gr.update(),
                        gr.update(),
                        gr.update(),
                    )

                # 2. 确定与净化声源 ID
                raw_sid = (sid_in or "").strip()
                if not raw_sid:
                    raw_sid = os.path.splitext(os.path.basename(src_path))[0]
                safe_sid = re.sub(r"[^a-zA-Z0-9_\-]", "_", raw_sid).strip("_")
                if not safe_sid:
                    safe_sid = f"custom_{int(time.time())}"

                # 3. 规范化转码为单声道 32-bit float WAV
                target_wav_path = os.path.join(UPLOADED_SOURCES_DIR, f"{safe_sid}.wav")
                try:
                    try:
                        w, in_sr = sf.read(src_path)
                    except Exception:
                        import librosa
                        w, in_sr = librosa.load(src_path, sr=None, mono=False)
                    if w.ndim > 1:
                        w = np.mean(w, axis=-1)
                    sf.write(target_wav_path, w.astype(np.float32), int(in_sr))
                except Exception as e:
                    return (
                        f"❌ **音频解码或转码失败**：{str(e)}",
                        gr.update(),
                        gr.update(),
                        gr.update(),
                    )

                # 4. 质检与 Embedding 提取 (串行显存锁保护)
                try:
                    with gpu_lock():
                        qc = preprocess_audio(target_wav_path)
                        engine = get_qwen_engine()
                        emb = _get_or_extract_embedding(safe_sid, target_wav_path, engine)
                except Exception as e:
                    if os.path.exists(target_wav_path):
                        try:
                            os.remove(target_wav_path)
                        except Exception:
                            pass
                    return (
                        f"❌ **声源质检或特征提取异常**：{str(e)}",
                        gr.update(),
                        gr.update(),
                        gr.update(),
                    )

                # 5. 记录审计日志
                audit.log_event(
                    action="SOURCE_UPLOADED",
                    voice_id=safe_sid,
                    details={
                        "path": target_wav_path,
                        "duration_s": qc.get("duration_s", 0.0),
                        "snr": qc.get("snr", 0.0),
                        "f0_median": qc.get("f0_median", 0.0),
                        "sr": qc.get("sr", in_sr),
                    },
                )

                # 6. 重新获取声源列表并保持当前选择不变
                new_choices = get_available_sources_list()
                src_c_choices = [("（不使用）", "")] + new_choices

                status_md = (
                    f"✅ **自定义声源入库成功！**\n\n"
                    f"- **声源 ID**: `{safe_sid}`\n"
                    f"- **文件格式**: `{qc.get('duration_s', 0.0):.2f}s` | `{qc.get('sr', 0)} Hz` | 单声道 WAV\n"
                    f"- **声学质检**: SNR `{qc.get('snr', 0.0):.1f} dB` | 中位 F0 `{qc.get('f0_median', 0.0):.1f} Hz` | 削波比 `{qc.get('clipping_ratio', 0.0)*100:.2f}%`\n"
                    f"- **特征向量**: 已成功提取并缓存 2048-dim 特征向量 (模长: `{float(torch.norm(emb)):.2f}`)\n"
                    f"\n💡 *声源下拉列表已实时刷新，可随时在下拉列表中选择 `{safe_sid}`。*"
                )

                return (
                    status_md,
                    gr.update(choices=new_choices, value=cur_a),
                    gr.update(choices=new_choices, value=cur_b),
                    gr.update(choices=src_c_choices, value=cur_c),
                )

            btn_upload_src.click(
                handle_upload_source,
                inputs=[upload_file, custom_sid_input, src_a, src_b, src_c],
                outputs=[upload_status, src_a, src_b, src_c],
            )

            def toggle_src_c(en):
                return gr.update(visible=en), gr.update(visible=en)

            enable_src_c.change(toggle_src_c, inputs=[enable_src_c], outputs=[src_c, weight_c])

            def update_master_text(mode, lang):
                if mode == "标准短句探针 (推荐)":
                    return get_probe_text(lang)
                elif mode == "标准长句母版":
                    return get_full_master_text(lang)
                return ""

            master_text_mode.change(update_master_text, inputs=[master_text_mode, master_lang], outputs=[custom_master_text])
            master_lang.change(update_master_text, inputs=[master_text_mode, master_lang], outputs=[custom_master_text])

            # 生成处理逻辑
            state_candidates = gr.State({})

            def run_preview_fusion(
                s_a, s_b, s_c, en_c, w_a, w_b, w_c,
                calibrated, cfg_op, boost,
                pitch_st, bright_st, breath_st, formant_st,
                praat_en, praat_p, praat_f,
                lang, icl_en, segmented, text, k_cand, seed,
            ):
                sources_list = [{"source_id": s_a, "weight": float(w_a)}, {"source_id": s_b, "weight": float(w_b)}]
                if en_c and s_c and float(w_c) > 0:
                    sources_list.append({"source_id": s_c, "weight": float(w_c)})

                total_w = sum(s["weight"] for s in sources_list)
                if total_w <= 0:
                    return "❌ 权重之和必须大于 0！", None, None, "", None, None, "", {}

                norm_weights = [s["weight"] / total_w for s in sources_list]

                op_code = cfg_op.split()[0]
                if op_code == "Auto":
                    op_code = "Auto"

                # 提取 embedding
                with gpu_lock():
                    engine = get_qwen_engine()
                    verifier = get_dual_verifier()
                    try:
                        from vf_fusion.score import get_cached_verifier_features, get_whisper_model
                        get_whisper_model()
                        for s in sources_list:
                            sp = _get_source_audio_path(s["source_id"])
                            if sp and os.path.exists(sp):
                                get_cached_verifier_features(verifier, sp)
                    except Exception:
                        pass
                    src_embs = []
                    src_f0s = []
                    for s in sources_list:
                        p = _get_source_audio_path(s["source_id"])
                        if not p:
                            return f"❌ 找不到声源音频: {s['source_id']}", None, None, "", None, None, "", {}
                        src_embs.append(_get_or_extract_embedding(s["source_id"], p, engine))
                        try:
                            qc = preprocess_audio(p)
                            src_f0s.append(qc.get("f0_median", 200.0))
                        except Exception:
                            src_f0s.append(200.0)

                    # 路由选择
                    if op_code == "Auto":
                        f0_diff = abs(src_f0s[0] - src_f0s[1])
                        op_code = "C2" if f0_diff > 80.0 else "C3"

                    eff_alpha = norm_weights[1]
                    if calibrated and len(sources_list) == 2:
                        pair_key = f"{sources_list[0]['source_id']}_{sources_list[1]['source_id']}"
                        cal_file = os.path.join(CALIBRATIONS_DIR, f"cal_{pair_key}.json")
                        if os.path.exists(cal_file):
                            try:
                                eff_alpha = calibrator.alpha_for_position(pair_key, norm_weights[1])
                            except Exception:
                                pass

                    mu_val = None
                    if op_code in ["C3", "C4"]:
                        mu_val, _ = load_mu()
                    fused_emb = fuse_pair(
                        src_embs[0],
                        src_embs[1],
                        alpha=eff_alpha,
                        config=op_code,
                        mu=mu_val,
                        residual_boost=float(boost),
                    )

                    if len(sources_list) >= 3 and norm_weights[2] > 0.01:
                        fused_emb = fuse_pair(fused_emb, src_embs[2], alpha=norm_weights[2], config="C2", residual_boost=1.0)

                    # 属性微调
                    axes = get_attribute_axes()
                    for attr_name, val in [("pitch", pitch_st), ("brightness", bright_st), ("breathiness", breath_st), ("formant", formant_st)]:
                        if abs(val) > 1e-4 and attr_name in axes:
                            fused_emb = steer_embedding(fused_emb, axes[attr_name], beta=float(val))

                    # 生成母版
                    target_text = text.strip() if text else get_probe_text(lang)
                    tag = f"web_fuse_{int(time.time())}"
                    cands_data = {}

                    res_audios = [None, None, None, None]
                    res_metrics = ["", ""]

                    print(f"[FusionStudio] 开始融合: op_code={op_code}, alpha={eff_alpha:.3f}, boost={boost}, text_len={len(target_text)}")

                    for idx in range(min(int(k_cand), 2)):
                        c_seed = int(seed) + idx * 101

                        t_m0_start = time.time()
                        print(f"[FusionStudio] Candidate {idx+1}: 正在使用 Qwen3-TTS 合成初版母版 M0 (seed={c_seed})...")

                        if segmented:
                            m0_wav, sr, segments, _ = engine.generate_segmented(
                                text=target_text, spk_embedding=fused_emb, lang=lang, seed=c_seed
                            )
                        else:
                            m0_wav, sr, _ = engine.generate(
                                text=target_text, spk_embedding=fused_emb, lang=lang, seed=c_seed
                            )
                            segments = [m0_wav]

                        if praat_en:
                            m0_wav = apply_praat_pitch_formant(
                                m0_wav, sr=sr, pitch_semitones=float(praat_p), formant_shift=float(praat_f)
                            )

                        m0_file = os.path.join(PREVIEWS_DIR, f"{tag}_c{idx+1}_m0.wav")
                        sf.write(m0_file, m0_wav.astype(np.float32), sr)

                        t_m0 = time.time() - t_m0_start
                        print(f"[FusionStudio] Candidate {idx+1}: M0 合成完毕，用时 {t_m0:.2f}s，开始评测客观指标...")

                        m0_m = calculate_all_metrics(
                            master_wav=m0_file,
                            master_text=target_text,
                            src_a_wav=_get_source_audio_path(sources_list[0]["source_id"]),
                            src_b_wav=_get_source_audio_path(sources_list[1]["source_id"]),
                            segments=segments,
                            lang=lang,
                            target_ratio_b=norm_weights[1],
                            verifier=verifier,
                        )
                        print(f"[FusionStudio] 📊 Candidate {idx+1} M0 评测完毕 (评测耗时: {m0_m.get('eval_cost_s', 0):.2f}s)，t_tilde={m0_m.get('t_tilde', 0):.3f}, CER={m0_m.get('cer', 0)*100:.2f}%, M3={m0_m.get('m3_cosine', 0):.4f}")

                        cands_data[f"Candidate {idx+1} - M0 (初版)"] = {
                            "path": m0_file,
                            "text": target_text,
                            "lang": lang,
                            "metrics": m0_m,
                            "sources": [s["source_id"] for s in sources_list],
                            "op_code": op_code,
                            "norm_weights": norm_weights,
                        }
                        res_audios[idx * 2] = m0_file

                        m1_file = None
                        m1_m = None
                        if icl_en:
                            t_m1_start = time.time()
                            print(f"[FusionStudio] Candidate {idx+1}: 正在执行自举 ICL 提示提质生成 M1...")
                            m1_text = target_text
                            m1_wav, m1_sr, _, _ = engine.generate_bootstrapped_icl(
                                m0_audio=m0_wav,
                                m0_sr=sr,
                                m0_text=target_text,
                                m1_text=m1_text,
                                fused_embedding=fused_emb,
                                lang=lang,
                                seed=c_seed,
                            )
                            m1_file = os.path.join(PREVIEWS_DIR, f"{tag}_c{idx+1}_m1.wav")
                            sf.write(m1_file, m1_wav.astype(np.float32), m1_sr)

                            t_m1 = time.time() - t_m1_start
                            print(f"[FusionStudio] Candidate {idx+1}: M1 生成完毕，用时 {t_m1:.2f}s，开始评测客观指标...")

                            m1_m = calculate_all_metrics(
                                master_wav=m1_file,
                                master_text=m1_text,
                                src_a_wav=_get_source_audio_path(sources_list[0]["source_id"]),
                                src_b_wav=_get_source_audio_path(sources_list[1]["source_id"]),
                                segments=[m1_wav],
                                lang=lang,
                                target_ratio_b=norm_weights[1],
                                verifier=verifier,
                            )
                            print(f"[FusionStudio] 📊 Candidate {idx+1} M1 评测完毕 (评测耗时: {m1_m.get('eval_cost_s', 0):.2f}s)，t_tilde={m1_m.get('t_tilde', 0):.3f}, CER={m1_m.get('cer', 0)*100:.2f}%, M3={m1_m.get('m3_cosine', 0):.4f}")

                            cands_data[f"Candidate {idx+1} - M1 (ICL 提质版)"] = {
                                "path": m1_file,
                                "text": m1_text,
                                "lang": lang,
                                "metrics": m1_m,
                                "sources": [s["source_id"] for s in sources_list],
                                "op_code": op_code,
                                "norm_weights": norm_weights,
                            }
                            res_audios[idx * 2 + 1] = m1_file

                        print(f"[FusionStudio] Candidate {idx+1}: 全部生成与评测完毕。")

                        # 格式化指标卡片 (完整对比展示 M0 与 M1，并消灭 LaTeX 转义异常)
                        def _fmt_met_card(cand_name: str, met: dict, target_b: float) -> str:
                            return (
                                f"**{cand_name} 客观评分**：\n"
                                f"- 实测占比 B (t_tilde): `{met.get('t_tilde', 0):.3f}` (请求目标: `{target_b:.3f}`, MAE: `{met.get('mae', 0):.3f}`)\n"
                                f"- 中位基频 F0: `{met.get('f0_median', 0):.1f} Hz` | 跨句自一致性 M3: `{met.get('m3_cosine', 0):.4f}`\n"
                                f"- 假名/汉字 CER: `{met.get('cer', 0)*100:.2f}%` | 声学 MOS-proxy: `{met.get('mos_proxy', 0):.2f}`\n"
                                f"- 防复制余弦 M6: `A={met.get('m6_cosine_a', 0):.3f}, B={met.get('m6_cosine_b', 0):.3f}` (安全阈值: `{met.get('m6_max_cosine', 0):.3f}`)"
                            )

                        m0_card = _fmt_met_card(f"M0 (初版)", m0_m, norm_weights[1])
                        if icl_en and m1_m:
                            m1_card = _fmt_met_card(f"M1 (ICL 提质版)", m1_m, norm_weights[1])
                            res_metrics[idx] = f"{m0_card}\n\n---\n\n{m1_card}"
                        else:
                            res_metrics[idx] = m0_card

                summary_md = (
                    f"✅ **融合成功** | 算子: `{op_code}` | 目标占比 B: `{norm_weights[1]*100:.1f}%` | "
                    f"生效 alpha: `{eff_alpha:.3f}` | Boost: `{boost}`"
                )

                return (
                    summary_md,
                    res_audios[0],
                    res_audios[1],
                    res_metrics[0],
                    res_audios[2],
                    res_audios[3],
                    res_metrics[1],
                    cands_data,
                )

            btn_generate.click(
                run_preview_fusion,
                inputs=[
                    src_a, src_b, src_c, enable_src_c, weight_a, weight_b, weight_c,
                    use_calibrated, config_op, residual_boost,
                    steer_pitch, steer_bright, steer_breath, steer_formant,
                    praat_enabled, praat_pitch, praat_formant,
                    master_lang, enable_icl, enable_segmented, custom_master_text, num_cand, rand_seed,
                ],
                outputs=[
                    preview_info,
                    cand1_m0_audio,
                    cand1_m1_audio,
                    cand1_metrics_md,
                    cand2_m0_audio,
                    cand2_m1_audio,
                    cand2_metrics_md,
                    state_candidates,
                ],
            )

            # 注册入库处理
            def run_commit(cand_choice, voice_id, notes, clean_16k, cands_dict):
                if not voice_id or not voice_id.strip():
                    return "❌ 请填写有效的 Voice ID！", gr.update(), gr.update(), gr.update(), gr.update()
                voice_id = voice_id.strip()

                if store.exists(voice_id, version=1):
                    return f"❌ 注册失败: Voice ID `{voice_id}@v1` 已存在！受不可变铁律保护，严禁覆盖！", gr.update(), gr.update(), gr.update(), gr.update()

                if not cands_dict or cand_choice not in cands_dict:
                    return "❌ 请先生成候选母版，并在下拉框中选择要提交的候选！", gr.update(), gr.update(), gr.update(), gr.update()

                target = cands_dict[cand_choice]
                cand_path = target["path"]
                cand_text = target["text"]
                cand_lang = target["lang"]
                metrics = target["metrics"]

                try:
                    asset = store.register_voice_asset(
                        voice_id=voice_id,
                        master_audio_path_or_wav=cand_path,
                        master_text=cand_text,
                        language=cand_lang,
                        sr=24000,
                        version=1,
                        voice_type="derived_fusion",
                        fusion_profile={
                            "committed_candidate": cand_choice,
                            "metrics": metrics,
                            "notes": notes,
                        },
                        generate_16k_ref=bool(clean_16k),
                        created_by="vf_workbench",
                        extra_metadata={"notes": notes, "metrics": metrics},
                    )

                    pack_dir = generate_listen_pack(
                        asset,
                        packs_dir=PACKS_DIR,
                        registry_dir=REGISTRY_DIR,
                    )

                    # 自动保存声源对校准文件
                    sources = target.get("sources", [])
                    latest_cal = None
                    if len(sources) == 2:
                        src_a, src_b = sources[0], sources[1]
                        norm_w = target.get("norm_weights", [0.5, 0.5])
                        t_tilde = metrics.get("t_tilde", norm_w[1])
                        op_code = target.get("op_code", "C3")
                        try:
                            saved_cal_path = calibrator.generate_and_save_calibration(
                                src_a=src_a,
                                src_b=src_b,
                                measured_points=[(norm_w[1], t_tilde)],
                                voice_id=asset.voice_id,
                                operator=op_code,
                            )
                            if isinstance(saved_cal_path, (list, tuple)):
                                saved_cal_file = saved_cal_path[0]
                            else:
                                saved_cal_file = saved_cal_path
                            latest_cal = os.path.basename(saved_cal_file)
                        except Exception as cal_err:
                            print(f"[Workbench] 保存校准文件警告: {cal_err}")

                    ref_info = (
                        f"`{asset.backend_profiles.voxcpm2.reference_audio}` (16,000 Hz, 纯净抗混叠)"
                        if clean_16k
                        else f"`{asset.master.wav}` (原生 24,000 Hz 高清母版，音质通透)"
                    )
                    res_msg = (
                        f"🎉 **不可变资产注册成功！**\n\n"
                        f"- **Voice ID**: `{asset.voice_id}@v1`\n"
                        f"- **Canonical Master**: `{asset.master.wav}` (SHA-256: `{asset.master.sha256[:16]}...`)\n"
                        f"- **VoxCPM2 参考模式**: {ref_info}\n"
                        f"- **试听包落盘路径**: `{pack_dir}`\n"
                        f"{f'- **校准文件已自动落盘**: `{latest_cal}`' if latest_cal else ''}"
                    )

                    all_vids = get_registered_voices_list()
                    all_cals = sorted([f for f in os.listdir(CALIBRATIONS_DIR) if f.startswith("cal_") and f.endswith(".json")])
                    sel_cal = latest_cal if (latest_cal and latest_cal in all_cals) else (all_cals[0] if all_cals else None)

                    return (
                        res_msg,
                        gr.update(choices=all_vids, value=asset.voice_id),
                        gr.update(value=load_registry_table()),
                        gr.update(choices=all_vids, value=asset.voice_id),
                        gr.update(choices=all_cals, value=sel_cal),
                    )
                except Exception as e:
                    return f"❌ 注册失败抛出异常: {str(e)}", gr.update(), gr.update(), gr.update(), gr.update()

        # -------------------------------------------------------------------
        # Tab 2: 零样本克隆试合成剧场
        # -------------------------------------------------------------------
        with gr.Tab("🎙️ Tab 2 — 零样本克隆试合成剧场 (Live TTS Playground)"):
            with gr.Row():
                with gr.Column(scale=5):
                    gr.Markdown("### 1. 声音资产与后端配置")
                    with gr.Row():
                        tts_voice_dropdown = gr.Dropdown(
                            choices=get_registered_voices_list(),
                            value=get_registered_voices_list()[0] if get_registered_voices_list() else None,
                            label="选择已注册 Voice ID",
                            info="已在资产库中注册的不可变声线，选择后将自动加载对应母版与元数据",
                            scale=8,
                        )
                        btn_refresh_voices = gr.Button("🔄 刷新列表", scale=2)

                    tts_voice_master_audio = gr.Audio(label="母版参考音频 (Master Audio)", type="filepath", interactive=False)
                    tts_voice_info_md = gr.Markdown("")

                    tts_ref_sr = gr.Radio(
                        choices=["24kHz 原生 master.wav (推荐，音质通透)", "16kHz 参考副本 (旧版兼容/降噪)"],
                        value="24kHz 原生 master.wav (推荐，音质通透)",
                        label="参考母版规格",
                        info="24kHz 母版保留全部高频泛音；16kHz 经滤波下采样，仅在后端有高频噪音时使用",
                    )

                    with gr.Row():
                        vox_available = is_voxcpm2_available()
                        tts_backend = gr.Radio(
                            choices=["VoxCPM2 CLI (48kHz 输出，默认)", "Qwen3-TTS ICL (24kHz 输出)"],
                            value="VoxCPM2 CLI (48kHz 输出，默认)" if vox_available else "Qwen3-TTS ICL (24kHz 输出)",
                            label="推理后端选择",
                            info="VoxCPM2 CLI 原生 48kHz 输出，适合高保真部署；Qwen3-TTS 24kHz，生成速度更快",
                        )
                        tts_vox_mode = gr.Radio(
                            choices=["reference (标准克隆 —— 推荐，跨语种通用)", "ultimate (极致续写克隆 —— 仅限同语种短句)"],
                            value="reference (标准克隆 —— 推荐，跨语种通用)",
                            label="VoxCPM2 克隆模式",
                            info="reference: 标准 cross-lingual 克隆；ultimate: 极致续写克隆（必须同语种母版且短句）",
                        )

                    gr.Markdown("### 2. 待合成台词与参数")
                    with gr.Row():
                        btn_preset_ja1 = gr.Button("日文短文本")
                        btn_preset_ja2 = gr.Button("日文长文本")
                        btn_preset_zh = gr.Button("中文文本")
                        btn_preset_en = gr.Button("英文文本")

                    tts_text_input = gr.Textbox(
                        label="待合成文本",
                        value="本日は晴天に恵まれ、穏やかな陽射しが街全体を優しく包み込んでいます。",
                        lines=3,
                    )

                    with gr.Row():
                        tts_lang = gr.Radio(choices=["ja", "zh", "en"], value="ja", label="目标语种")
                        tts_cfg = gr.Slider(1.5, 4.0, value=2.5, step=0.1, label="CFG Scale (默认 2.5)", info="对参考母版音色的遵循强度。日语推荐2.5，中文推荐3.0，英语推荐2.0")
                        tts_temp = gr.Slider(0.5, 1.2, value=1.0, step=0.05, label="Temperature", info="采样随机性与抑扬顿挫感。1.0 标准，降低更平稳，升高表现力更强")

                    with gr.Row():
                        tts_timesteps = gr.Slider(5, 25, value=10, step=1, label="Timesteps (默认 10)", info="声学扩散解码步数。10 步兼顾质量与速度，20 步极致音质")
                        tts_seed = gr.Number(value=42, label="Seed", precision=0, info="随机种子。固定种子可复现相同的语调走势")

                    btn_run_tts = gr.Button("🔊 立即克隆合成", variant="primary", size="lg")

                with gr.Column(scale=7):
                    gr.Markdown("### 3. 克隆合成结果与实时诊断")
                    tts_out_audio = gr.Audio(label="合成输出音频 (原生 48kHz / 24kHz)", type="filepath")
                    tts_meta_md = gr.Markdown(
                        ""
                        if is_voxcpm2_available()
                        else "ℹ️ 当前未检测到 VoxCPM2 CLI，已默认使用 Qwen3-TTS ICL 后端；如需启用 48kHz VoxCPM2 请在 `.env` 配置 `VOXCPM2_CLI_PATH`"
                    )
                    tts_cmd_box = gr.Textbox(label="实际执行的底层 CLI 指令", lines=2, interactive=False)

            # Tab 2 联动逻辑
            def refresh_voice_list():
                vids = get_registered_voices_list()
                first_val = vids[0] if vids else None
                return gr.update(choices=vids, value=first_val)

            btn_refresh_voices.click(refresh_voice_list, outputs=[tts_voice_dropdown])

            def update_selected_voice_info(vid):
                if not vid:
                    return None, ""
                try:
                    asset = store.get_voice_asset(vid)
                    vdir = store.get_asset_version_dir(vid, asset.version)
                    master_p = os.path.join(vdir, "master.wav")
                    vox_prof = getattr(getattr(asset, "backend_profiles", None), "voxcpm2", None)
                    ref_16k_p = vox_prof.reference_audio if (vox_prof and hasattr(vox_prof, "reference_audio")) else os.path.join(vdir, "reference_audio.wav")
                    has_16k = os.path.exists(ref_16k_p)
                    info = (
                        f"**Voice 资产详情**：\n"
                        f"- 母版语言: `{asset.master.language}` | 母版时长: `{asset.master.duration_s}s`\n"
                        f"- 24kHz 原生母版: `{master_p}` (推荐)\n"
                        f"- 16k 参考副本: `{'已生成 (' + ref_16k_p + ')' if has_16k else '未生成 (使用 24k 原生母版)'}`\n"
                        f"- 注册类型: `{asset.type}` | SHA-256: `{asset.master.sha256[:12]}...`"
                    )
                    return master_p, info
                except Exception:
                    return None, "读取失败"

            tts_voice_dropdown.change(update_selected_voice_info, inputs=[tts_voice_dropdown], outputs=[tts_voice_master_audio, tts_voice_info_md])

            # 预设台词填入 (标准四项规范文案)
            btn_preset_ja1.click(lambda: ("本日は晴天に恵まれ、穏やかな陽射しが街全体を優しく包み込んでいます。", "ja"), outputs=[tts_text_input, tts_lang])
            btn_preset_ja2.click(lambda: ("静かな午後の光が差し込む部屋で、温かいお茶を片手に本を開く時間は、心を穏やかに満たしてくれる大切なひとときです。窓の外では木々の葉が風に揺れています。", "ja"), outputs=[tts_text_input, tts_lang])
            btn_preset_zh.click(lambda: ("这是一个非常平静而美丽的午后，微风轻轻拂过树梢，温暖的阳光洒满整个房间，让人感到无比安心。", "zh"), outputs=[tts_text_input, tts_lang])
            btn_preset_en.click(lambda: ("Reading an inspiring book with a warm cup of tea brings genuine peace of mind on a quiet afternoon.", "en"), outputs=[tts_text_input, tts_lang])

            # 在线克隆推理 (适配 24k/16k 参考母版规格与 Qwen/VoxCPM 双后端)
            def run_live_tts(vid, backend_label, vox_mode_label, ref_sr_label, text, lang, cfg, temp, timesteps, seed):
                if not vid:
                    return None, "❌ 请先选择已注册的 Voice ID！", ""
                if not text or not text.strip():
                    return None, "❌ 请输入待合成台词！", ""

                backend = "voxcpm2" if "VoxCPM2" in backend_label else "qwen"
                vox_fallback_notice = ""
                if backend == "voxcpm2" and not is_voxcpm2_available():
                    backend = "qwen"
                    vox_fallback_notice = (
                        "> ℹ️ 当前未检测到 VoxCPM2 CLI，已默认使用 Qwen3-TTS ICL 后端；"
                        "如需启用 48kHz VoxCPM2 请在 `.env` 配置 `VOXCPM2_CLI_PATH`。\n\n"
                    )
                mode = "reference" if "reference" in vox_mode_label else "ultimate"

                asset = store.get_voice_asset(vid)
                vdir = store.get_asset_version_dir(vid, asset.version)
                master_24k_p = os.path.join(vdir, "master.wav")
                vox_prof = getattr(getattr(asset, "backend_profiles", None), "voxcpm2", None)
                ref_16k_p = vox_prof.reference_audio if (vox_prof and hasattr(vox_prof, "reference_audio")) else os.path.join(vdir, "reference_audio.wav")

                use_24k = "24kHz" in str(ref_sr_label)
                fallback_occurred = False
                if use_24k:
                    chosen_ref_audio = master_24k_p
                else:
                    if os.path.exists(ref_16k_p):
                        chosen_ref_audio = ref_16k_p
                    else:
                        chosen_ref_audio = master_24k_p
                        fallback_occurred = True

                out_fname = f"workbench_tts_{vid}_{int(time.time())}_{int(seed)}.wav"
                out_path = os.path.join(TMP_EXCHANGE_DIR, out_fname)

                t0 = time.time()
                cli_cmd = ""

                with gpu_lock():
                    if backend == "voxcpm2":
                        # 显存串行管控: 卸载 Qwen 与 Verifier 到 CPU，确保 8GB GPU 显存独占
                        offload_all_models_to_cpu(voice_id=vid, lang=lang, mode=mode)

                        adapter = get_voxcpm_adapter()
                        try:
                            adapter.register(asset)
                        except Exception:
                            pass
                        wav, sr, meta = adapter.render(
                            voice_id=vid,
                            text=text.strip(),
                            lang=lang,
                            mode=mode,
                            cfg=float(cfg),
                            seed=int(seed),
                            timesteps=int(timesteps),
                            temperature=float(temp),
                            registry_dir=REGISTRY_DIR,
                            ref_audio_path=chosen_ref_audio,
                        )
                        cli_cmd = meta.get("cli_command", "")
                    else:
                        print(f"[LiveTTS] 正在使用 Qwen3-TTS 合成: voice_id={vid}, lang={lang}, text_len={len(text.strip())}...")
                        engine = get_qwen_engine()
                        wav, sr, meta = engine.generate_with_voice_asset(
                            voice_asset=asset,
                            text=text.strip(),
                            lang=lang,
                            seed=int(seed),
                            master_wav_path=chosen_ref_audio,
                        )
                        cli_cmd = (
                            f"python vf_cli.py synth --voice_id {vid} "
                            f'--text "{text.strip()}" --lang {lang} --backend qwen '
                            f"--ref_audio \"{chosen_ref_audio}\" --seed {int(seed)}"
                        )

                    sf.write(out_path, wav.astype(np.float32), sr)

                elapsed = time.time() - t0
                dur = len(wav) / sr
                rtf = elapsed / dur if dur > 0 else 0.0

                if backend == "qwen":
                    print(
                        f"[LiveTTS] Qwen3-TTS 合成完毕: voice_id={vid}, lang={lang}, "
                        f"dur={dur:.2f}s, elapsed={elapsed:.2f}s, rtf={rtf:.3f}"
                    )

                if fallback_occurred:
                    ref_display = f"⚠️ 16kHz 参考副本未生成，已自动回退到 24kHz 原生母版 ({os.path.basename(master_24k_p)})"
                elif use_24k:
                    ref_display = f"24kHz 原生母版 ({os.path.basename(master_24k_p)})"
                else:
                    ref_display = f"16kHz 参考副本 ({os.path.basename(chosen_ref_audio)})"

                meta_info = (
                    f"{vox_fallback_notice}"
                    f"✅ **合成完成**\n\n"
                    f"- **后端**: `{backend}` (模式: `{mode}`)\n"
                    f"- **参考音频**: `{ref_display}`\n"
                    f"- **采样率**: `{sr} Hz` ({'原生 48kHz' if sr==48000 else '24kHz'})\n"
                    f"- **音频时长**: `{dur:.2f} s` | **推理耗时**: `{elapsed:.2f} s` | **RTF**: `{rtf:.3f}`"
                )

                return out_path, meta_info, cli_cmd

            btn_run_tts.click(
                run_live_tts,
                inputs=[
                    tts_voice_dropdown, tts_backend, tts_vox_mode, tts_ref_sr, tts_text_input,
                    tts_lang, tts_cfg, tts_temp, tts_timesteps, tts_seed,
                ],
                outputs=[tts_out_audio, tts_meta_md, tts_cmd_box],
            )

        # -------------------------------------------------------------------
        # Tab 3: 资产库管理与 Fish S2 Pro 导出中心
        # -------------------------------------------------------------------
        with gr.Tab("📦 Tab 3 — 资产库管理与导出中心 (Voice Registry & Export)"):
            gr.Markdown("### 1. 已固化 Voice 资产清单")

            def load_registry_table():
                assets = store.list_voice_assets()
                rows = []
                for a in assets:
                    rows.append([
                        a["voice_id"],
                        f"v{a['version']}",
                        a["type"],
                        a["master_language"],
                        f"{a['duration_s']}s",
                        a["dir"],
                    ])
                return rows

            registry_table = gr.Dataframe(
                headers=["Voice ID", "版本", "类型", "母版语言", "时长", "存储路径"],
                value=load_registry_table(),
                interactive=False,
            )
            btn_refresh_table = gr.Button("🔄 刷新资产清单与下拉列表")

            gr.Markdown("### 2. 语音库导出与跨环境部署 (Fish S2 Pro / VoxCPM2)")
            with gr.Row():
                export_vid_input = gr.Dropdown(
                    choices=get_registered_voices_list(),
                    value=get_registered_voices_list()[0] if get_registered_voices_list() else None,
                    label="选择要导出的 Voice ID",
                    scale=6,
                )
                btn_export_fish = gr.Button("📤 一键生成 Fish S2 Pro 导出包", variant="primary", scale=3)
                btn_update_vox_pack = gr.Button("🎧 更新 VoxCPM2 本地试听包", scale=3)

            def refresh_all_registry_ui():
                tbl = load_registry_table()
                vids = get_registered_voices_list()
                first_val = vids[0] if vids else None
                return tbl, gr.update(choices=vids, value=first_val), gr.update(choices=vids, value=first_val)

            btn_refresh_table.click(
                refresh_all_registry_ui,
                outputs=[registry_table, export_vid_input, tts_voice_dropdown],
            )

            export_result_md = gr.Markdown("")

            def export_fish_pack_action(vid):
                if not vid:
                    return "❌ 请选择 Voice ID！"
                try:
                    asset = store.get_voice_asset(vid)
                    vdir = store.get_asset_version_dir(vid, asset.version)
                    safe_vid = vid.replace("/", "_")
                    fish_pack_dir = os.path.join(PACKS_DIR, f"fish_{safe_vid}")
                    os.makedirs(fish_pack_dir, exist_ok=True)

                    shutil.copy2(os.path.join(vdir, "master.wav"), os.path.join(fish_pack_dir, "master.wav"))
                    shutil.copy2(os.path.join(vdir, "master_text.txt"), os.path.join(fish_pack_dir, "master_text.txt"))

                    readme_content = f"""Fish Audio S2 Pro 语音库注册指南 (Voice ID: {vid})
======================================================================
1. 启动 Fish Audio GUI 客户端；
2. 进入「语音库管理」，点击「新建自定义音色」；
3. 音色名称填入: {vid}
4. 上传参考音频: 选择本文件夹下的 master.wav (24kHz 原生高清母版)
5. 参考音频台词: 复制本文件夹下 master_text.txt 的全部文字并粘贴
6. 点击「保存并注册」，即可在推理界面直接选用该融合音色！
"""
                    with open(os.path.join(fish_pack_dir, "README.txt"), "w", encoding="utf-8") as f:
                        f.write(readme_content)

                    win_path = wsl_to_win_path(fish_pack_dir)
                    return (
                        f"✅ **Fish S2 Pro 语音库导出成功！**\n\n"
                        f"- **WSL 目录**: `{fish_pack_dir}`\n"
                        f"- **Windows 绝对路径 (方便一键复制)**: `{win_path}`\n\n"
                        f"已包含: `master.wav`, `master_text.txt`, `README.txt`"
                    )
                except Exception as e:
                    return f"❌ 导出失败: {str(e)}"

            def export_vox_pack_action(vid):
                if not vid:
                    return "❌ 请选择 Voice ID！"
                try:
                    asset = store.get_voice_asset(vid)
                    pack_dir = generate_listen_pack(asset, packs_dir=PACKS_DIR, registry_dir=REGISTRY_DIR)
                    win_path = wsl_to_win_path(pack_dir)
                    return (
                        f"✅ **VoxCPM2 本地试听包更新成功！**\n\n"
                        f"- **Windows 绝对路径 (可直接双击运行)**: `{win_path}`\n\n"
                        f"已包含 16kHz 纯净参考副本与一键批处理: `run_reference.bat`, `run_ultimate.bat`, `listening_sheet.csv`"
                    )
                except Exception as e:
                    return f"❌ 更新失败: {str(e)}"

            btn_export_fish.click(export_fish_pack_action, inputs=[export_vid_input], outputs=[export_result_md])
            btn_update_vox_pack.click(export_vox_pack_action, inputs=[export_vid_input], outputs=[export_result_md])

        # -------------------------------------------------------------------
        # Tab 4: 校准曲线与系统审计白盒视图
        # -------------------------------------------------------------------
        with gr.Tab("📈 Tab 4 — 校准曲线与系统审计白盒视图 (Calibration & Audit Logs)"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 1. 声源对等渗回归校准曲线数据")
                    with gr.Row():
                        cal_files = sorted([f for f in os.listdir(CALIBRATIONS_DIR) if f.startswith("cal_") and f.endswith(".json")])
                        cal_dropdown = gr.Dropdown(choices=cal_files, value=cal_files[0] if cal_files else None, label="选择校准文件", scale=8)
                        btn_refresh_cal = gr.Button("🔄 刷新校准文件", scale=2)

                    cal_data_json = gr.JSON(label="校准参数与网格数据")

                    def load_cal_data(fname):
                        if not fname:
                            return {}
                        with open(os.path.join(CALIBRATIONS_DIR, fname), "r", encoding="utf-8") as f:
                            return json.load(f)

                    def refresh_cal_list():
                        cals = sorted([f for f in os.listdir(CALIBRATIONS_DIR) if f.startswith("cal_") and f.endswith(".json")])
                        first_c = cals[0] if cals else None
                        data = load_cal_data(first_c)
                        return gr.update(choices=cals, value=first_c), data

                    cal_dropdown.change(load_cal_data, inputs=[cal_dropdown], outputs=[cal_data_json])
                    btn_refresh_cal.click(refresh_cal_list, outputs=[cal_dropdown, cal_data_json])

                with gr.Column(scale=1):
                    gr.Markdown("### 2. 系统白盒操作审计日志 (audit.jsonl)")
                    btn_refresh_audit = gr.Button("🔄 刷新审计日志")
                    audit_display = gr.JSON(label="最新 20 条系统审计记录")

                    def load_audit_records():
                        log_file = os.path.join(REGISTRY_DIR, "audit.jsonl")
                        records = []
                        if os.path.exists(log_file):
                            with open(log_file, "r", encoding="utf-8") as f:
                                lines = f.readlines()
                                for line in lines[-20:]:
                                    if line.strip():
                                        try:
                                            records.append(json.loads(line))
                                        except Exception:
                                            pass
                        return records[::-1]

                    btn_refresh_audit.click(load_audit_records, outputs=[audit_display])

        # -------------------------------------------------------------------
        # 跨 Tab 全局 Commit 联动绑定
        # -------------------------------------------------------------------
        btn_commit.click(
            run_commit,
            inputs=[commit_cand_choice, commit_voice_id, commit_notes, commit_16k_clean, state_candidates],
            outputs=[commit_status, tts_voice_dropdown, registry_table, export_vid_input, cal_dropdown],
        )

    return demo
