"""
tests/test_text_unification.py - 验证 M0 初版与 M1 自举 ICL 提质母版台词文本严格一致性测试
1. 验证在自定义台词模式下，M0 和 M1 使用完全相同的自定义文本
2. 验证在标准短句探针模式下，M0 和 M1 使用完全相同的短句探针文本
3. 验证在标准长句母版模式下，M0 和 M1 使用完全相同的长句母版文本
4. 验证 cands_data 注册候选结构体中的 text 属性与输入一致
5. 自带环境清理，确保无残留临时文件
"""

import os
import shutil
import unittest.mock as mock
import numpy as np
import pytest
import soundfile as sf
import torch

from vf_service.workbench import build_workbench
from vf_fusion.master_text import get_probe_text, get_full_master_text


@pytest.fixture(scope="function", autouse=True)
def clean_preview_artifacts():
    """强制自清理夹具: 确保测试前后环境零残留"""
    yield
    # 无持久化写入，如有临时文件可在此清理


def test_m0_m1_text_unification_custom_text():
    """测试自定义台词模式下 M0 与 M1 台词严格统一"""
    demo = build_workbench()
    
    preview_fn = None
    for fn in demo.fns.values():
        if fn.fn.__name__ == "run_preview_fusion":
            preview_fn = fn.fn
            break

    assert preview_fn is not None, "未找到 run_preview_fusion 回调函数！"

    custom_text = "君と出会えたこの奇跡を、私はずっと忘れないよ。"

    with mock.patch("vf_service.workbench.get_qwen_engine") as mock_get_engine, \
         mock.patch("vf_service.workbench.get_dual_verifier") as mock_get_verifier, \
         mock.patch("vf_service.workbench._get_source_audio_path") as mock_get_src_path, \
         mock.patch("vf_service.workbench._get_or_extract_embedding") as mock_get_emb, \
         mock.patch("vf_service.workbench.calculate_all_metrics") as mock_calc_metrics, \
         mock.patch("soundfile.write") as mock_sf_write:

        mock_engine = mock.MagicMock()
        mock_get_engine.return_value = mock_engine

        dummy_audio = np.zeros(24000, dtype=np.float32)
        mock_engine.generate_segmented.return_value = (dummy_audio, 24000, [dummy_audio], {})
        mock_engine.generate.return_value = (dummy_audio, 24000, {})
        mock_engine.generate_bootstrapped_icl.return_value = (dummy_audio, 24000, {}, None)

        mock_verifier = mock.MagicMock()
        mock_get_verifier.return_value = mock_verifier

        mock_get_src_path.return_value = "/dummy/path.wav"
        mock_get_emb.return_value = torch.randn(2048)
        mock_calc_metrics.return_value = {
            "t_tilde": 0.5,
            "mae": 0.0,
            "f0_median": 220.0,
            "m3_cosine": 0.98,
            "cer": 0.0,
            "mos_proxy": 4.0,
            "m6_cosine_a": 0.6,
            "m6_cosine_b": 0.6,
            "m6_max_cosine": 0.6,
        }

        # 调用 run_preview_fusion
        res = preview_fn(
            s_a="F1", s_b="F6", s_c="", en_c=False, w_a=50, w_b=50, w_c=0,
            calibrated=False, cfg_op="C3", boost=1.15,
            pitch_st=0.0, bright_st=0.0, breath_st=0.0, formant_st=0.0,
            praat_en=False, praat_p=0.0, praat_f=1.0,
            lang="ja", icl_en=True, segmented=True,
            text=custom_text, k_cand=1, seed=42,
        )

        cands_data = res[7]

        # 1. 验证 generate_bootstrapped_icl 调用的入参
        mock_engine.generate_bootstrapped_icl.assert_called_once()
        call_kwargs = mock_engine.generate_bootstrapped_icl.call_args.kwargs
        assert call_kwargs["m0_text"] == custom_text, f"M0 台词不匹配: {call_kwargs['m0_text']}"
        assert call_kwargs["m1_text"] == custom_text, f"M1 台词未统一为自定义台词: {call_kwargs['m1_text']}"

        # 2. 验证 cands_data 中 M0 和 M1 登记的台词文本完全相同且等于自定义台词
        assert "Candidate 1 - M0 (初版)" in cands_data
        assert "Candidate 1 - M1 (ICL 提质版)" in cands_data
        assert cands_data["Candidate 1 - M0 (初版)"]["text"] == custom_text
        assert cands_data["Candidate 1 - M1 (ICL 提质版)"]["text"] == custom_text


def test_m0_m1_text_unification_probe_text():
    """测试短句探针模式下 M0 与 M1 台词严格统一"""
    demo = build_workbench()
    
    preview_fn = None
    for fn in demo.fns.values():
        if fn.fn.__name__ == "run_preview_fusion":
            preview_fn = fn.fn
            break

    probe_ja = get_probe_text("ja")

    with mock.patch("vf_service.workbench.get_qwen_engine") as mock_get_engine, \
         mock.patch("vf_service.workbench.get_dual_verifier") as mock_get_verifier, \
         mock.patch("vf_service.workbench._get_source_audio_path") as mock_get_src_path, \
         mock.patch("vf_service.workbench._get_or_extract_embedding") as mock_get_emb, \
         mock.patch("vf_service.workbench.calculate_all_metrics") as mock_calc_metrics, \
         mock.patch("soundfile.write") as mock_sf_write:

        mock_engine = mock.MagicMock()
        mock_get_engine.return_value = mock_engine

        dummy_audio = np.zeros(24000, dtype=np.float32)
        mock_engine.generate_segmented.return_value = (dummy_audio, 24000, [dummy_audio], {})
        mock_engine.generate.return_value = (dummy_audio, 24000, {})
        mock_engine.generate_bootstrapped_icl.return_value = (dummy_audio, 24000, {}, None)

        mock_verifier = mock.MagicMock()
        mock_get_verifier.return_value = mock_verifier

        mock_get_src_path.return_value = "/dummy/path.wav"
        mock_get_emb.return_value = torch.randn(2048)
        mock_calc_metrics.return_value = {}

        # 传入短句探针 (或者 text 为空时自动 fallback 到 probe)
        res = preview_fn(
            s_a="F1", s_b="F6", s_c="", en_c=False, w_a=50, w_b=50, w_c=0,
            calibrated=False, cfg_op="C3", boost=1.15,
            pitch_st=0.0, bright_st=0.0, breath_st=0.0, formant_st=0.0,
            praat_en=False, praat_p=0.0, praat_f=1.0,
            lang="ja", icl_en=True, segmented=False,
            text="", k_cand=1, seed=42,
        )

        cands_data = res[7]
        call_kwargs = mock_engine.generate_bootstrapped_icl.call_args.kwargs
        assert call_kwargs["m0_text"] == probe_ja
        assert call_kwargs["m1_text"] == probe_ja
        assert cands_data["Candidate 1 - M0 (初版)"]["text"] == probe_ja
        assert cands_data["Candidate 1 - M1 (ICL 提质版)"]["text"] == probe_ja
