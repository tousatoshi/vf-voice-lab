"""
tests/test_registry.py - 资产仓库与不可变性单元测试
"""

import os
import shutil
import tempfile
import numpy as np
import pytest
import soundfile as sf

from vf_registry.store import VoiceRegistryStore, ImmutableAssetError, QualityCheckError
from vf_registry.schema import VoiceAsset
from vf_registry.audit import AuditLogger


@pytest.fixture
def temp_registry_env():
    """环境隔离与强制自清理"""
    tmp_dir = tempfile.mkdtemp(prefix="vf_test_registry_")
    store = VoiceRegistryStore(root_dir=tmp_dir)
    audit = AuditLogger(log_path=os.path.join(tmp_dir, "audit.jsonl"))
    yield store, audit, tmp_dir
    # 彻底清理隔离目录
    shutil.rmtree(tmp_dir, ignore_errors=True)


def create_synthetic_audio(path: str, sr: int = 24000, duration_s: float = 2.0, amp: float = 0.8):
    """构造标准合成音频"""
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    wav = amp * np.sin(2 * np.pi * 300.0 * t)
    sf.write(path, wav.astype(np.float32), sr)
    return path


def test_registry_asset_registration_and_retrieval(temp_registry_env):
    store, audit, tmp_dir = temp_registry_env
    wav_path = os.path.join(tmp_dir, "test_input.wav")
    create_synthetic_audio(wav_path, sr=24000, duration_s=1.5, amp=0.8)

    asset = store.register_voice_asset(
        voice_id="test_voice_001",
        master_audio_path_or_wav=wav_path,
        master_text="これはテスト音声です。",
        language="ja",
        sr=24000,
        version=1,
    )

    assert asset.voice_id == "test_voice_001"
    assert asset.version == 1
    assert asset.master.language == "ja"
    assert asset.master.sr == 24000
    assert asset.backend_profiles.voxcpm2 is not None

    # 读取验证
    loaded = store.get_voice_asset("test_voice_001", version=1)
    assert loaded.voice_id == asset.voice_id
    assert loaded.master.sha256 == asset.master.sha256


def test_registry_immutability_enforcement(temp_registry_env):
    """验证不可变性铁律: 严禁重复覆盖已注册版本"""
    store, audit, tmp_dir = temp_registry_env
    wav_path = os.path.join(tmp_dir, "test_input.wav")
    create_synthetic_audio(wav_path, sr=24000, duration_s=1.0, amp=0.8)

    store.register_voice_asset(
        voice_id="immutable_voice",
        master_audio_path_or_wav=wav_path,
        master_text="初回登録テキスト",
        version=1,
    )

    # 尝试再次覆盖写入同一版本，必须抛出 ImmutableAssetError
    with pytest.raises(ImmutableAssetError) as exc_info:
        store.register_voice_asset(
            voice_id="immutable_voice",
            master_audio_path_or_wav=wav_path,
            master_text="改ざん試行テキスト",
            version=1,
        )
    assert "strictly forbidden by immutability policy" in str(exc_info.value)


def test_registry_16k_ref_compliance(temp_registry_env):
    """验证后端 16k 副本规格: 必须 16kHz、单声道且 peak >= 0.55, RMS >= 0.06"""
    store, audit, tmp_dir = temp_registry_env
    # 构造极微弱低电平音频，验证自动二次增益补偿是否生效
    wav_path = os.path.join(tmp_dir, "weak_input.wav")
    create_synthetic_audio(wav_path, sr=24000, duration_s=1.0, amp=0.01)

    asset = store.register_voice_asset(
        voice_id="weak_voice",
        master_audio_path_or_wav=wav_path,
        master_text="微弱信号補正テスト",
        version=1,
        generate_16k_ref=True,
    )

    ref_filename = asset.backend_profiles.voxcpm2.reference_audio
    ref_path = os.path.join(store.get_asset_version_dir("weak_voice", 1), ref_filename)
    assert os.path.exists(ref_path)

    w, sr = sf.read(ref_path)
    assert sr == 16000
    peak = np.max(np.abs(w))
    rms = np.sqrt(np.mean(w ** 2))
    assert peak >= 0.55
    assert rms >= 0.06


def test_registry_audit_logging(temp_registry_env):
    """验证白盒审计日志记录"""
    store, audit, tmp_dir = temp_registry_env
    audit.log_event(
        action="TEST_ACTION",
        voice_id="audit_voice_01",
        version=1,
        command_line="voxcpm2-cli.exe -t 'test'",
        details={"status": "OK"},
    )
    records = audit.query_events_for_voice("audit_voice_01")
    assert len(records) == 1
    assert records[0]["action"] == "TEST_ACTION"
    assert records[0]["command_line"] == "voxcpm2-cli.exe -t 'test'"
