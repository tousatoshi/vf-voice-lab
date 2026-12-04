"""
tests/test_backends.py - 渲染后端与手动试听包单元测试
"""

import json
import os
import shutil
import tempfile
import pytest
import soundfile as sf
import numpy as np

from vf_backends.voxcpm_adapter import split_text_for_voxcpm, wsl_to_win_path
from vf_backends.listen_pack import generate_listen_pack, STANDARD_SCENARIOS
from vf_registry.schema import VoiceAsset, MasterSpec, BackendProfilesSpec, BackendProfileVoxCPM2


@pytest.fixture
def temp_backend_env():
    """环境隔离与自动清理"""
    tmp_dir = tempfile.mkdtemp(prefix="vf_test_backend_")
    yield tmp_dir
    shutil.rmtree(tmp_dir, ignore_errors=True)


def test_split_text_for_voxcpm_short_text():
    """短文本应维持不切分"""
    text = "短例文です。"
    segs = split_text_for_voxcpm(text, max_chars=45)
    assert len(segs) == 1
    assert segs[0] == text


def test_split_text_for_voxcpm_long_text():
    """长文本必须被自动切分为 <= 45 字的子句 (方案 §4.3 约束)"""
    long_text = (
        "静かな午後の光が差し込む部屋で、温かいお茶を片手に本を開く時間は、"
        "心を穏やかに満たしてくれる大切なひとときであり、日々の喧騒を忘れさせてくれる至福の瞬間です。"
    )
    segs = split_text_for_voxcpm(long_text, max_chars=45)
    assert len(segs) >= 2
    for s in segs:
        assert len(s) <= 45
    assert "".join(segs).replace("、", "").replace("。", "") == long_text.replace("、", "").replace("。", "")


def test_wsl_to_win_path_conversion():
    """验证 WSL2 路径转换为 Windows 路径"""
    wsl_p = "/mnt/c/models/VoxCPM2/model/test.wav"
    win_p = wsl_to_win_path(wsl_p)
    assert win_p.startswith("C:")
    assert "VoxCPM2" in win_p


def test_voxcpm2_availability_graceful_detection(monkeypatch, tmp_path):
    """验证未配置 VoxCPM2 CLI 时 is_voxcpm2_available() 安全返回 False"""
    from vf_service import config

    monkeypatch.setenv("VOXCPM2_CLI_PATH", str(tmp_path / "nonexistent_voxcpm2.exe"))
    assert config.is_voxcpm2_available() is False


def test_listen_pack_generation(temp_backend_env):
    """验证手动试听包生成完整性"""
    tmp_dir = temp_backend_env

    # 构造虚构 VoiceAsset 与模拟参考音频
    safe_vid = "mock_voice_p1"
    mock_reg_dir = os.path.join(tmp_dir, "registry", "voices", safe_vid, "v1")
    os.makedirs(mock_reg_dir, exist_ok=True)
    ref_wav_path = os.path.join(mock_reg_dir, "vf_mock_ref48k.wav")
    sf.write(ref_wav_path, np.zeros(48000, dtype=np.float32), 48000)

    asset = VoiceAsset(
        voice_id="mock_voice_p1",
        version=1,
        master=MasterSpec(
            wav="master.wav",
            sha256="fake_sha",
            text="マスターテキストです。",
            language="ja",
            duration_s=5.0,
        ),
        backend_profiles=BackendProfilesSpec(
            voxcpm2=BackendProfileVoxCPM2(
                reference_audio="vf_mock_ref48k.wav",
                prompt_text="マスターテキストです。",
            )
        )
    )

    packs_out = os.path.join(tmp_dir, "packs")
    pack_dir = generate_listen_pack(asset, packs_dir=packs_out, registry_dir=os.path.join(tmp_dir, "registry"))

    assert os.path.exists(pack_dir)
    assert os.path.exists(os.path.join(pack_dir, "run_reference.bat"))
    assert os.path.exists(os.path.join(pack_dir, "run_ultimate.bat"))
    assert os.path.exists(os.path.join(pack_dir, "listening_sheet.csv"))

    # 检查批处理文件编码与指令格式
    with open(os.path.join(pack_dir, "run_reference.bat"), "r", encoding="utf-8") as f:
        content = f.read()
    assert "chcp 65001" in content
    assert "voxcpm2-cli.exe" in content


def test_qwen_adapter_vector_mode(temp_backend_env):
    """验证 QwenAdapter 在 mode='vector' 下调用 engine.generate 且参数完全合规"""
    from unittest.mock import MagicMock
    import torch
    from vf_backends.qwen_adapter import QwenAdapter

    tmp_dir = temp_backend_env
    mock_reg_dir = os.path.join(tmp_dir, "registry/voices/mock_p1/v1")
    os.makedirs(mock_reg_dir, exist_ok=True)
    master_wav = os.path.join(mock_reg_dir, "master.wav")
    sf.write(master_wav, np.zeros(24000, dtype=np.float32), 24000)

    asset = VoiceAsset(
        voice_id="mock_p1",
        version=1,
        master=MasterSpec(
            wav="master.wav",
            sha256="fake_sha",
            text="マスターテキストです。",
            language="ja",
            duration_s=1.0,
        ),
    )

    adapter = QwenAdapter()
    adapter.registered_voices["mock_p1"] = asset

    mock_engine = MagicMock()
    mock_engine.generate.return_value = (np.zeros(24000, dtype=np.float32), 24000, {"rtf": 0.1})
    adapter._engine = mock_engine

    # 原工作区临时重定向 registry 目录
    orig_cwd = os.getcwd()
    os.chdir(tmp_dir)
    try:
        dummy_emb = torch.randn(1, 1024)
        wav_out, sr_out, meta = adapter.render(
            voice_id="mock_p1",
            text="目標テキストです。",
            mode="vector",
            spk_embedding=dummy_emb,
        )
        assert sr_out == 24000
        assert meta["backend"] == "qwen"
        assert meta["mode"] == "vector"

        # 验证 engine.generate 被正确调用，且未传入已废弃的 ref_sr 等参数
        mock_engine.generate.assert_called_once()
        call_kwargs = mock_engine.generate.call_args.kwargs
        assert "spk_embedding" in call_kwargs
        assert "ref_sr" not in call_kwargs
        assert "ref_audio" not in call_kwargs
        assert "ref_text" not in call_kwargs
        assert "x_vector_only" not in call_kwargs
    finally:
        os.chdir(orig_cwd)


def test_qwen_adapter_bootstrapped_icl_mode(temp_backend_env):
    """验证 QwenAdapter 在 reference/icl 模式下调用 engine.generate_bootstrapped_icl"""
    from unittest.mock import MagicMock
    import torch
    from vf_backends.qwen_adapter import QwenAdapter

    tmp_dir = temp_backend_env
    mock_reg_dir = os.path.join(tmp_dir, "registry/voices/mock_p1/v1")
    os.makedirs(mock_reg_dir, exist_ok=True)
    master_wav = os.path.join(mock_reg_dir, "master.wav")
    sf.write(master_wav, np.zeros(24000, dtype=np.float32), 24000)

    asset = VoiceAsset(
        voice_id="mock_p1",
        version=1,
        master=MasterSpec(
            wav="master.wav",
            sha256="fake_sha",
            text="マスターテキストです。",
            language="ja",
            duration_s=1.0,
        ),
    )

    adapter = QwenAdapter()
    adapter.registered_voices["mock_p1"] = asset

    mock_engine = MagicMock()
    mock_engine.generate_bootstrapped_icl.return_value = (
        np.zeros(24000, dtype=np.float32),
        24000,
        {"rtf": 0.1},
        None,
    )
    adapter._engine = mock_engine

    orig_cwd = os.getcwd()
    os.chdir(tmp_dir)
    try:
        dummy_fused_emb = torch.randn(1, 1024)
        wav_out, sr_out, meta = adapter.render(
            voice_id="mock_p1",
            text="ICL目標テキストです。",
            mode="reference",
            fused_embedding=dummy_fused_emb,
        )
        assert sr_out == 24000
        assert meta["backend"] == "qwen"
        assert meta["mode"] == "reference"

        # 验证 generate_bootstrapped_icl 被正确调用
        mock_engine.generate_bootstrapped_icl.assert_called_once()
        call_kwargs = mock_engine.generate_bootstrapped_icl.call_args.kwargs
        assert call_kwargs["m0_text"] == "マスターテキストです。"
        assert call_kwargs["m1_text"] == "ICL目標テキストです。"
        assert torch.equal(call_kwargs["fused_embedding"], dummy_fused_emb)
    finally:
        os.chdir(orig_cwd)


def test_tts_endpoint_graceful_fallback_without_voxcpm2(temp_backend_env, monkeypatch):
    """验证未安装 VoxCPM2 时 /v1/tts 自动优雅回退至 Qwen3-TTS ICL 且零崩溃"""
    from unittest.mock import MagicMock
    from fastapi.testclient import TestClient
    from vf_service import api as api_mod
    from vf_registry.store import VoiceRegistryStore
    from vf_registry.audit import AuditLogger

    tmp_dir = temp_backend_env
    tmp_store = VoiceRegistryStore(root_dir=os.path.join(tmp_dir, "registry"))
    tmp_audit = AuditLogger(log_path=os.path.join(tmp_dir, "registry", "audit.jsonl"))

    wav_in = os.path.join(tmp_dir, "src.wav")
    sf.write(wav_in, np.zeros(24000, dtype=np.float32), 24000)
    tmp_store.register_voice_asset(
        voice_id="fallback_mock_v1",
        master_audio_path_or_wav=wav_in,
        master_text="テスト音声",
        language="ja",
        sr=24000,
    )

    mock_engine = MagicMock()
    mock_engine.generate_with_voice_asset.return_value = (
        np.zeros(24000, dtype=np.float32),
        24000,
        {"infer_time_s": 0.1},
    )

    monkeypatch.setattr(api_mod, "store", tmp_store)
    monkeypatch.setattr(api_mod, "audit", tmp_audit)
    monkeypatch.setattr(api_mod, "TMP_EXCHANGE_DIR", tmp_dir)
    monkeypatch.setattr(api_mod, "is_voxcpm2_available", lambda: False)
    monkeypatch.setattr(api_mod, "get_qwen_engine", lambda: mock_engine)

    client = TestClient(api_mod.app)
    res = client.post(
        "/v1/tts",
        json={
            "voice_id": "fallback_mock_v1",
            "backend": "voxcpm2",
            "mode": "reference",
            "text": "こんにちは",
            "language": "ja",
            "seed": 42,
        },
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["backend"] == "qwen"
    assert data["sr"] == 24000
    assert os.path.exists(data["audio_path"])


def test_workbench_default_backend_without_voxcpm2(monkeypatch):
    """验证未安装 VoxCPM2 时 Tab 2 默认选择 Qwen3-TTS ICL 并展示温和提示"""
    from vf_service import workbench as wb_mod

    monkeypatch.setattr(wb_mod, "is_voxcpm2_available", lambda: False)
    demo = wb_mod.build_workbench()

    radios = [c for c in demo.blocks.values() if getattr(c, "label", None) == "推理后端选择"]
    assert len(radios) == 1
    assert radios[0].value == "Qwen3-TTS ICL (24kHz 输出)"

    mds = [
        c for c in demo.blocks.values()
        if hasattr(c, "value") and isinstance(c.value, str) and "VOXCPM2_CLI_PATH" in c.value
    ]
    assert len(mds) >= 1


def test_workbench_light_theme_header_contrast():
    """验证明亮主题下工作台顶部横幅标题具有强制高对比度浅色样式"""
    from vf_service import workbench as wb_mod

    assert "--body-text-color: #f8fafc !important" in wb_mod.WORKBENCH_CSS
    assert ".header-box .prose *" in wb_mod.WORKBENCH_CSS
    assert "color: #f8fafc !important" in wb_mod.WORKBENCH_CSS

    demo = wb_mod.build_workbench()
    html_vals = [
        getattr(c, "value", "")
        for c in demo.blocks.values()
        if isinstance(getattr(c, "value", None), str) and "VisuForge Voice Fusion Lab" in getattr(c, "value", "")
    ]
    assert html_vals, "Missing header HTML component"
    assert any("color:#ffffff !important" in v for v in html_vals)


def test_download_models_ecapa_completeness_and_socks_sanitization(tmp_path, monkeypatch):
    """验证 ECAPA 完整 5 文件校验与 socks5 all_proxy 清理逻辑"""
    from scripts.download_models import _is_ecapa_complete, _sanitize_socks_proxy_if_unsupported

    ec = tmp_path / "ecapa"
    ec.mkdir()
    (ec / "hyperparams.yaml").write_text("dummy: 1\n", encoding="utf-8")
    (ec / "embedding_model.ckpt").write_bytes(b"0" * (1024 * 1024 + 16))
    # 缺少 mean_var_norm_emb.ckpt / classifier.ckpt / label_encoder.txt 时必须判定不完整
    assert _is_ecapa_complete(ec) is False

    (ec / "mean_var_norm_emb.ckpt").write_bytes(b"norm")
    (ec / "classifier.ckpt").write_bytes(b"0" * (1024 * 1024 + 16))
    assert _is_ecapa_complete(ec) is False

    (ec / "label_encoder.txt").write_text("0\n1\n", encoding="utf-8")
    assert _is_ecapa_complete(ec) is True

    monkeypatch.setenv("http_proxy", "http://127.0.0.1:10808")
    monkeypatch.setenv("all_proxy", "socks5://127.0.0.1:10808")
    _sanitize_socks_proxy_if_unsupported()
    assert "all_proxy" not in os.environ
    assert os.environ["http_proxy"] == "http://127.0.0.1:10808"


def test_dual_verifier_offline_without_label_encoder_ckpt(tmp_path, monkeypatch):
    """验证缺失 label_encoder.ckpt 且断网离线 (HF_HUB_OFFLINE=1) 时 DualVerifier 仍可纯本地加载"""
    from vf_fusion.verifiers import DualVerifier
    from vf_service.config import get_ecapa_model_path, get_wavlm_model_path

    ec_src = get_ecapa_model_path()
    wl_src = get_wavlm_model_path()
    if not os.path.exists(ec_src) or not os.path.exists(wl_src):
        pytest.skip("Local ECAPA/WavLM weights not present")

    ec_fresh = tmp_path / "ecapa_fresh"
    ec_fresh.mkdir()
    for fname in ("hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt", "classifier.ckpt", "label_encoder.txt"):
        shutil.copy2(os.path.join(ec_src, fname), ec_fresh / fname)

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    verifier = DualVerifier(ecapa_path=str(ec_fresh), wavlm_path=wl_src, device="cpu", means_cache_path="")
    assert verifier.ecapa is not None
    assert verifier.wavlm_model is not None


def test_system_shutdown_endpoint_and_workbench_button(monkeypatch):
    """验证 /v1/system/shutdown、模型卸载、审计写入、延时退出与前端停止按钮"""
    import threading
    from fastapi.testclient import TestClient
    from vf_service import api as api_mod
    from vf_service import workbench as wb_mod

    audit_file = os.path.join(api_mod.REGISTRY_DIR, "audit.jsonl")
    existed_before = os.path.exists(audit_file)
    orig_lines = []
    if existed_before:
        with open(audit_file, "r", encoding="utf-8") as f:
            orig_lines = f.readlines()

    exit_called = []
    scheduled_delays = []
    orig_timer = threading.Timer

    class ImmediateFakeTimer:
        def __init__(self, interval, function, args=None, kwargs=None):
            scheduled_delays.append(interval)
            self.daemon = False
            self._fn = function

        def start(self):
            self._fn()

    monkeypatch.setattr(api_mod.threading, "Timer", ImmediateFakeTimer)
    monkeypatch.setattr(api_mod, "_perform_clean_exit", lambda: exit_called.append("EXITED"))

    try:
        client = TestClient(api_mod.app)
        resp = client.post("/v1/system/shutdown")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "shutting_down"
        assert "服务已安全停止" in body["message"]
        assert scheduled_delays == [0.6]
        assert exit_called == ["EXITED"]

        # 确认 audit.jsonl 已追加 system_shutdown 事件
        assert os.path.exists(audit_file)
        with open(audit_file, "r", encoding="utf-8") as f:
            last_ev = json.loads(f.readlines()[-1])
        assert last_ev["action"] == "system_shutdown"
        assert last_ev["voice_id"] == "SYSTEM"

        # 确认前端工作台包含停机按钮与全新纯净副标题
        demo = wb_mod.build_workbench()
        all_values = [
            getattr(c, "value", "")
            for c in demo.blocks.values()
            if isinstance(getattr(c, "value", None), str)
        ]
        assert any("停止服务并释放显存" in v for v in all_values)
        assert any("零样本多音色融合与可控声音资产工作台" in v for v in all_values)
    finally:
        monkeypatch.setattr(api_mod.threading, "Timer", orig_timer)
        if not existed_before:
            if os.path.exists(audit_file):
                os.remove(audit_file)
        else:
            with open(audit_file, "w", encoding="utf-8") as f:
                f.writelines(orig_lines)
