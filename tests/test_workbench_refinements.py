"""
tests/test_workbench_refinements.py - 工作台与声学细节精修验证测试
"""

import os
import shutil
import tempfile
import json
import numpy as np
import pytest
import soundfile as sf

from vf_registry.store import VoiceRegistryStore
from vf_backends.listen_pack import generate_listen_pack
from vf_fusion.calibrate import VoiceCalibrator


@pytest.fixture
def temp_test_env():
    """环境隔离与强制自清理"""
    tmp_root = tempfile.mkdtemp(prefix="vf_test_refinements_")
    registry_dir = os.path.join(tmp_root, "registry")
    packs_dir = os.path.join(tmp_root, "packs")
    calibrations_dir = os.path.join(tmp_root, "calibrations")
    os.makedirs(registry_dir, exist_ok=True)
    os.makedirs(packs_dir, exist_ok=True)
    os.makedirs(calibrations_dir, exist_ok=True)

    store = VoiceRegistryStore(root_dir=registry_dir)
    calibrator = VoiceCalibrator(calibrations_dir=calibrations_dir)

    yield {
        "root": tmp_root,
        "registry_dir": registry_dir,
        "packs_dir": packs_dir,
        "calibrations_dir": calibrations_dir,
        "store": store,
        "calibrator": calibrator,
    }

    # Teardown: 彻底清理所有测试生成的目录与临时数据
    shutil.rmtree(tmp_root, ignore_errors=True)


def create_synthetic_audio(path: str, sr: int = 24000, duration_s: float = 2.0, amp: float = 0.8):
    """构造标准合成音频 (24kHz)"""
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False)
    wav = amp * np.sin(2 * np.pi * 330.0 * t)
    sf.write(path, wav.astype(np.float32), sr)
    return path


def test_generate_16k_ref_false_by_default(temp_test_env):
    """验证需求 1: generate_16k_ref=False 时保持 24kHz 原生母版，不生成 16k 副本，消除电话音质"""
    store = temp_test_env["store"]
    tmp_root = temp_test_env["root"]
    wav_path = os.path.join(tmp_root, "input_24k.wav")
    create_synthetic_audio(wav_path, sr=24000, duration_s=1.5)

    asset = store.register_voice_asset(
        voice_id="vf_clean_24k_voice",
        master_audio_path_or_wav=wav_path,
        master_text="これは24k原生テスト音声です。",
        language="ja",
        sr=24000,
        version=1,
        generate_16k_ref=False,
    )

    vdir = store.get_asset_version_dir("vf_clean_24k_voice", 1)
    master_path = os.path.join(vdir, "master.wav")

    assert os.path.exists(master_path), "master.wav 必须存在"
    assert asset.master.sr == 24000, "母版采样率必须为 24000"
    assert asset.backend_profiles.voxcpm2.reference_audio == "master.wav", "参考音频必须指向 master.wav"
    # 验证目录中不存在任何额外的 16k 降采样音频
    wav_files = [f for f in os.listdir(vdir) if f.endswith(".wav")]
    assert wav_files == ["master.wav"], f"目录中严禁有多余的 16k 音频: {wav_files}"


def test_generate_16k_ref_true_optional(temp_test_env):
    """验证需求 1: 当显式指定 generate_16k_ref=True 时生成 16kHz 抗混叠副本"""
    store = temp_test_env["store"]
    tmp_root = temp_test_env["root"]
    wav_path = os.path.join(tmp_root, "input_for_16k.wav")
    create_synthetic_audio(wav_path, sr=24000, duration_s=1.5)

    asset = store.register_voice_asset(
        voice_id="vf_resampled_16k_voice",
        master_audio_path_or_wav=wav_path,
        master_text="これは16kリサンプルテスト音声です。",
        language="ja",
        sr=24000,
        version=1,
        generate_16k_ref=True,
    )

    vdir = store.get_asset_version_dir("vf_resampled_16k_voice", 1)
    ref_audio_name = asset.backend_profiles.voxcpm2.reference_audio
    assert ref_audio_name != "master.wav", "generate_16k_ref=True 时参考音频不能是 master.wav"
    assert ref_audio_name.endswith(".wav")

    ref_16k_path = os.path.join(vdir, ref_audio_name)
    assert os.path.exists(ref_16k_path), f"{ref_audio_name} 必须在版本目录中生成"
    info = sf.info(ref_16k_path)
    assert info.samplerate == 16000, "生成的参考副本采样率必须为 16000 Hz"


def test_listen_pack_fallback_to_master(temp_test_env):
    """验证需求 1: 当无 16k 副本时，试听包正确使用 master.wav 生成批处理脚本"""
    store = temp_test_env["store"]
    packs_dir = temp_test_env["packs_dir"]
    registry_dir = temp_test_env["registry_dir"]
    tmp_root = temp_test_env["root"]

    wav_path = os.path.join(tmp_root, "input_pack.wav")
    create_synthetic_audio(wav_path, sr=24000, duration_s=1.0)

    asset = store.register_voice_asset(
        voice_id="vf_pack_test_voice",
        master_audio_path_or_wav=wav_path,
        master_text="パックテスト音声です。",
        language="ja",
        sr=24000,
        version=1,
        generate_16k_ref=False,
    )

    pack_dir = generate_listen_pack(asset, packs_dir=packs_dir, registry_dir=registry_dir)
    assert os.path.exists(pack_dir)
    assert os.path.exists(os.path.join(pack_dir, "master.wav"))

    bat_ref = os.path.join(pack_dir, "run_reference.bat")
    assert os.path.exists(bat_ref)
    with open(bat_ref, "r", encoding="utf-8") as f:
        content = f.read()
    assert "master.wav" in content, "批处理必须正确指向实际存在的 master.wav"


def test_auto_calibration_generation_and_lookup(temp_test_env):
    """验证需求 5: Commit 后自动拟合并保存校准文件 cal_{vid}_{src_a}_{src_b}.json 与 cal_{src_a}_{src_b}.json"""
    calibrator = temp_test_env["calibrator"]
    calibrations_dir = temp_test_env["calibrations_dir"]

    # 模拟在目标 t=0.5 处实测 t_tilde=0.42
    saved_paths = calibrator.generate_and_save_calibration(
        src_a="F1",
        src_b="F6",
        measured_points=[(0.5, 0.42)],
        voice_id="vf_fusion_f1_f6_test",
        operator="C3",
    )

    assert isinstance(saved_paths, list), "返回应该为落盘路径列表"
    for p in saved_paths:
        assert os.path.exists(p), f"校准文件 {p} 必须落盘存在"

    base_pair_path = os.path.join(calibrations_dir, "cal_F1_F6.json")
    assert os.path.exists(base_pair_path), "通用声源对校准文件 cal_F1_F6.json 也必须同步生成"

    with open(base_pair_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["pair_id"] == "F1_F6"
    assert data["operator"] == "C3"
    assert "isotonic_fit_grid" in data
    assert len(data["isotonic_fit_grid"]) > 0
    assert "sample_points" in data

    # 验证反查
    alpha_star = calibrator.alpha_for_position("F1_F6", 0.5)
    assert isinstance(alpha_star, float)
    # 因为在 0.5 处实测 0.42 偏小，补偿 alpha* 应当大于 0.5（修正非线性漂移）
    assert alpha_star > 0.5, f"实测 0.42 偏小，补偿 alpha* 应当 > 0.5，当前为 {alpha_star}"
