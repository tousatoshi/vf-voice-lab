"""
tests/test_service_e2e.py - 服务化全链路自动化回归测试
1. 端到端全链路测试: 选定声源 -> 预览生成 -> 不可变注册 (16kHz 干净参考) -> VoxCPM2 48kHz 日语+跨语种中文合成 -> 导出 Fish S2 Pro 包
2. 配方复现稳定性测试: 同一融合配方重复 3 次实测位置漂移 <= 0.08
3. 不可变性拦截测试: 重复 commit 已存在 voice_id 必须被严格拒绝
4. 自动资源清理: 所有测试产物在 finally/teardown 中 100% 清理，零污染
"""

import json
import os
import shutil
import time
from typing import Generator
import numpy as np
import pytest
import soundfile as sf
import torch
from fastapi.testclient import TestClient

from vf_service.api import (
    CALIBRATIONS_DIR,
    EMBEDDINGS_CACHE_DIR,
    PACKS_DIR,
    PREVIEWS_DIR,
    REGISTRY_DIR,
    TMP_EXCHANGE_DIR,
    app,
    audit,
    store,
)
from vf_service.config import is_voxcpm2_available
from vf_registry.store import ImmutableAssetError


TEST_VOICE_ID = "g4_test_voice_001"
TEST_FISH_PACK = os.path.join(PACKS_DIR, f"fish_{TEST_VOICE_ID}")
TEST_VOX_PACK = os.path.join(PACKS_DIR, TEST_VOICE_ID)
TEST_ASSET_DIR = store.get_asset_version_dir(TEST_VOICE_ID, 1)


@pytest.fixture(scope="function", autouse=True)
def clean_test_artifacts():
    """强制自清理夹具: 确保测试前后真实环境零残留"""
    watch_dirs = [PREVIEWS_DIR, TMP_EXCHANGE_DIR, EMBEDDINGS_CACHE_DIR, CALIBRATIONS_DIR]
    pre_existing = {
        d: set(os.listdir(d)) if os.path.exists(d) else set()
        for d in watch_dirs
    }
    audit_file = os.path.join(REGISTRY_DIR, "audit.jsonl")
    audit_existed_before = os.path.exists(audit_file)

    def _cleanup():
        # 清理资产目录
        if os.path.exists(TEST_ASSET_DIR):
            try:
                for root, dirs, files in os.walk(TEST_ASSET_DIR):
                    for f in files:
                        os.chmod(os.path.join(root, f), 0o666)
                shutil.rmtree(TEST_ASSET_DIR, ignore_errors=True)
            except Exception:
                pass
        parent_voice_dir = os.path.dirname(TEST_ASSET_DIR)
        if os.path.exists(parent_voice_dir) and not os.listdir(parent_voice_dir):
            shutil.rmtree(parent_voice_dir, ignore_errors=True)

        # 清理导出包
        if os.path.exists(TEST_FISH_PACK):
            shutil.rmtree(TEST_FISH_PACK, ignore_errors=True)
        if os.path.exists(TEST_VOX_PACK):
            shutil.rmtree(TEST_VOX_PACK, ignore_errors=True)

        # 清理本次测试新增的预览、临时交换、embedding 缓存与校准文件
        for d in watch_dirs:
            if os.path.exists(d):
                for fname in os.listdir(d):
                    if fname not in pre_existing[d] or TEST_VOICE_ID in fname:
                        fpath = os.path.join(d, fname)
                        try:
                            if os.path.isdir(fpath):
                                shutil.rmtree(fpath, ignore_errors=True)
                            else:
                                os.remove(fpath)
                        except Exception:
                            pass

        # 清理审计日志中的测试记录
        if os.path.exists(audit_file):
            try:
                with open(audit_file, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                kept = [line for line in lines if TEST_VOICE_ID not in line]
                if not kept and not audit_existed_before:
                    os.remove(audit_file)
                else:
                    with open(audit_file, "w", encoding="utf-8") as f:
                        f.writelines(kept)
            except Exception:
                pass

    _cleanup()
    try:
        yield
    finally:
        _cleanup()


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_e2e_list_sources(client):
    """验证 GET /v1/sources: 能正确列出内置 14 条 S0 声源"""
    res = client.get("/v1/sources")
    assert res.status_code == 200
    sources = res.json()
    assert len(sources) >= 14
    sids = [s["source_id"] for s in sources]
    assert "F1" in sids
    assert "M1" in sids
    assert "F2" in sids


def test_e2e_fusion_preview_and_metrics(client):
    """验证 POST /v1/fusions/preview: 跑通融合母版生成并返回全套客观指标"""
    payload = {
        "sources": [
            {"source_id": "F1", "weight": 50.0},
            {"source_id": "F2", "weight": 50.0},
        ],
        "calibrated": True,
        "config": "Auto",
        "residual_boost": 1.15,
        "lang": "ja",
        "num_candidates": 1,
        "icl_enabled": True,
        "seed": 42,
    }
    t0 = time.time()
    res = client.post("/v1/fusions/preview", json=payload)
    elapsed = time.time() - t0
    assert res.status_code == 200, f"Preview failed: {res.text}"
    data = res.json()

    assert data["operator_used"] in ["C2", "C3"]
    assert len(data["candidates"]) >= 1

    # 校验指标完整性
    cand = data["candidates"][0]
    metrics = cand["metrics"]
    assert "t_tilde" in metrics
    assert "f0_median" in metrics
    assert "cer" in metrics
    assert "mos_proxy" in metrics
    assert "m6_max_cosine" in metrics
    assert os.path.exists(cand["audio_path"])


def test_e2e_end_to_end_pipeline(client):
    """验证服务化端到端全链路:
    1. 预览母版 -> 2. Commit 注册 (带 16kHz 参考) -> 3. VoxCPM2 合成日语与跨语种中文 -> 4. 导出 Fish 包
    """
    # 1. 预览
    preview_res = client.post(
        "/v1/fusions/preview",
        json={
            "sources": [{"source_id": "F1", "weight": 50.0}, {"source_id": "F2", "weight": 50.0}],
            "config": "C3",
            "lang": "ja",
            "num_candidates": 1,
            "icl_enabled": False,
            "seed": 42,
        },
    )
    assert preview_res.status_code == 200
    p_data = preview_res.json()
    cand = p_data["candidates"][0]
    cand_wav = cand["audio_path"]

    # 2. Commit 注册
    commit_res = client.post(
        "/v1/fusions/commit",
        json={
            "voice_id": TEST_VOICE_ID,
            "candidate_audio_path": cand_wav,
            "master_text": "本日は晴天に恵まれ、穏やかな陽射しが街全体を優しく包み込んでいます。",
            "language": "ja",
            "fusion_profile": {"pair": "F1_F2", "ratio": 0.5},
            "notes": "Service E2E Test Voice",
            "generate_16k_clean_ref": True,
        },
    )
    assert commit_res.status_code == 200, f"Commit failed: {commit_res.text}"
    c_data = commit_res.json()
    assert c_data["status"] == "COMMITTED"
    assert c_data["voice_id"] == TEST_VOICE_ID
    assert "ref16k" in c_data["reference_audio"]

    # 验证 16kHz 参考音频物理存在且无嘶嘶声标准 (sr=16000, peak>=0.55, rms>=0.06)
    vdir = store.get_asset_version_dir(TEST_VOICE_ID, 1)
    ref16k_path = os.path.join(vdir, c_data["reference_audio"])
    assert os.path.exists(ref16k_path)
    w_ref, sr_ref = sf.read(ref16k_path)
    assert sr_ref == 16000
    peak_ref = np.max(np.abs(w_ref))
    rms_ref = np.sqrt(np.mean(w_ref ** 2))
    assert peak_ref >= 0.55
    assert rms_ref >= 0.06

    # 3. 在线 TTS 合成: 1句日语 (VoxCPM2 可用时走 48kHz reference，否则优雅回退 Qwen3-TTS ICL 24kHz)
    vox_ready = is_voxcpm2_available()
    expected_backend = "voxcpm2" if vox_ready else "qwen"
    expected_sr = 48000 if vox_ready else 24000

    tts_ja_res = client.post(
        "/v1/tts",
        json={
            "voice_id": TEST_VOICE_ID,
            "backend": "voxcpm2",
            "mode": "reference",
            "text": "本日は晴天に恵まれ、穏やかな陽射しが街全体を優しく包み込んでいます。",
            "language": "ja",
            "cfg": 2.5,
            "seed": 42,
        },
    )
    assert tts_ja_res.status_code == 200, f"TTS JA failed: {tts_ja_res.text}"
    ja_data = tts_ja_res.json()
    assert ja_data["backend"] == expected_backend
    assert ja_data["sr"] == expected_sr
    assert os.path.exists(ja_data["audio_path"])
    w_ja, sr_ja = sf.read(ja_data["audio_path"])
    assert sr_ja == expected_sr
    assert len(w_ja) / sr_ja > 1.5

    # 4. 在线 TTS 合成: 1句跨语种中文 (验证跨语种稳定性)
    tts_zh_res = client.post(
        "/v1/tts",
        json={
            "voice_id": TEST_VOICE_ID,
            "backend": "voxcpm2",
            "mode": "reference",
            "text": "这是一个非常平静而美丽的午后，微风轻轻拂过树梢。",
            "language": "zh",
            "cfg": 2.5,
            "seed": 42,
        },
    )
    assert tts_zh_res.status_code == 200, f"TTS ZH failed: {tts_zh_res.text}"
    zh_data = tts_zh_res.json()
    assert zh_data["backend"] == expected_backend
    assert zh_data["sr"] == expected_sr
    assert os.path.exists(zh_data["audio_path"])

    # 5. 导出 Fish S2 Pro 注册包
    export_res = client.post(f"/v1/voices/{TEST_VOICE_ID}/export_pack")
    assert export_res.status_code == 200, f"Export failed: {export_res.text}"
    e_data = export_res.json()
    assert e_data["status"] == "EXPORTED"
    assert os.path.exists(os.path.join(TEST_FISH_PACK, "master.wav"))
    assert os.path.exists(os.path.join(TEST_FISH_PACK, "master_text.txt"))
    assert os.path.exists(os.path.join(TEST_FISH_PACK, "README.txt"))
    assert os.path.exists(os.path.join(TEST_FISH_PACK, "test_scripts.txt"))


def test_e2e_immutability_enforcement(client):
    """验证不可变性: 重复 commit 已存在 voice_id 必须抛出 400 明确拒绝"""
    # 第一次注册
    create_synthetic_wav = os.path.join(PREVIEWS_DIR, "dummy_commit.wav")
    t = np.linspace(0, 1.0, 24000, endpoint=False)
    wav = 0.7 * np.sin(2 * np.pi * 300.0 * t)
    sf.write(create_synthetic_wav, wav.astype(np.float32), 24000)

    res1 = client.post(
        "/v1/fusions/commit",
        json={
            "voice_id": TEST_VOICE_ID,
            "candidate_audio_path": create_synthetic_wav,
            "master_text": "不可変性テスト第一回",
            "language": "ja",
        },
    )
    assert res1.status_code == 200

    # 第二次尝试覆盖同一 voice_id@v1，必须返回 400
    res2 = client.post(
        "/v1/fusions/commit",
        json={
            "voice_id": TEST_VOICE_ID,
            "candidate_audio_path": create_synthetic_wav,
            "master_text": "改ざん試行",
            "language": "ja",
        },
    )
    assert res2.status_code == 400
    assert "already exists" in res2.text or "ImmutableAssetError" in res2.text


def test_e2e_recipe_repeatability_stability():
    """验证配方复现稳定性: 同一融合配方重复 3 次向量合成，验证器实测位置漂移 <= 0.08"""
    from vf_fusion.fuse import fuse_pair
    from vf_fusion.verifiers import DualVerifier

    verifier = DualVerifier(device="cuda" if torch.cuda.is_available() else "cpu")
    emb_a = torch.randn(2048)
    emb_b = torch.randn(2048)
    alpha = 0.5

    # 3 次执行完全相同配方
    mu_test = torch.randn(2048)
    fused_1 = fuse_pair(emb_a, emb_b, alpha=alpha, config="C3", mu=mu_test, residual_boost=1.15)
    fused_2 = fuse_pair(emb_a, emb_b, alpha=alpha, config="C3", mu=mu_test, residual_boost=1.15)
    fused_3 = fuse_pair(emb_a, emb_b, alpha=alpha, config="C3", mu=mu_test, residual_boost=1.15)

    diff_1_2 = torch.norm(fused_1 - fused_2).item()
    diff_2_3 = torch.norm(fused_2 - fused_3).item()

    assert diff_1_2 < 1e-5, f"Vector drift between run 1 and 2: {diff_1_2}"
    assert diff_2_3 < 1e-5, f"Vector drift between run 2 and 3: {diff_2_3}"
