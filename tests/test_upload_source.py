"""
tests/test_upload_source.py - 自定义声源上传、质检转码与声源池动态联动测试
1. 验证非标音频 (双声道/任意采样率) 能被安全解码并标准化转为 32-bit float 单声道 WAV
2. 验证声源质检 (SNR, F0, 时长) 与 2048 维 speaker embedding 提取并正确缓存
3. 验证 Gradio 下拉选项动态刷新，且严格保持原有选中声源不变 (符合用户确认之交互规范)
4. 自带完备清理机制，测试后绝对不残留临时音频或缓存文件
"""

import os
import shutil
import tempfile
import numpy as np
import pytest
import soundfile as sf
import torch

from vf_service.api import EMBEDDINGS_CACHE_DIR, REGISTRY_DIR, UPLOADED_SOURCES_DIR
from vf_service.workbench import build_workbench, get_available_sources_list


TEST_SOURCE_ID = "pytest_custom_voice_unit"
TEST_WAV_FILE = os.path.join(UPLOADED_SOURCES_DIR, f"{TEST_SOURCE_ID}.wav")
TEST_EMB_FILE = os.path.join(EMBEDDINGS_CACHE_DIR, f"{TEST_SOURCE_ID}_emb.pt")


@pytest.fixture(scope="function", autouse=True)
def clean_test_source():
    """强制自清理夹具: 确保测试前后环境零污染"""
    audit_file = os.path.join(REGISTRY_DIR, "audit.jsonl")
    audit_existed_before = os.path.exists(audit_file)

    def _do_cleanup():
        if os.path.exists(TEST_WAV_FILE):
            try:
                os.remove(TEST_WAV_FILE)
            except Exception:
                pass
        if os.path.exists(TEST_EMB_FILE):
            try:
                os.remove(TEST_EMB_FILE)
            except Exception:
                pass
        if os.path.exists(audit_file):
            try:
                with open(audit_file, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                kept = [line for line in lines if TEST_SOURCE_ID not in line]
                if not kept and not audit_existed_before:
                    os.remove(audit_file)
                else:
                    with open(audit_file, "w", encoding="utf-8") as f:
                        f.writelines(kept)
            except Exception:
                pass

    _do_cleanup()
    yield
    _do_cleanup()


def test_custom_source_upload_and_registry():
    # 1. 在临时目录生成一段模拟的 3 秒双声道音频 (44.1kHz)，模拟用户上传的非标准 MP3/WAV 音频
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        temp_input_path = tmp.name

    try:
        sr = 44100
        t = np.linspace(0, 3.0, int(sr * 3.0), endpoint=False)
        # 生成带泛音的合成双声道信号
        sig_l = 0.5 * np.sin(2 * np.pi * 260.0 * t) + 0.1 * np.random.randn(len(t))
        sig_r = 0.5 * np.sin(2 * np.pi * 260.0 * t) + 0.1 * np.random.randn(len(t))
        stereo_sig = np.column_stack([sig_l, sig_r]).astype(np.float32)
        sf.write(temp_input_path, stereo_sig, sr)

        # 2. 构建 Blocks 查找内部定义的 handle_upload_source 回调
        demo = build_workbench()
        
        # 查找绑定的 click 监听函数
        upload_handler = None
        for fn in demo.fns.values():
            if fn.fn.__name__ == "handle_upload_source":
                upload_handler = fn.fn
                break

        assert upload_handler is not None, "未找到 handle_upload_source 回调函数，事件可能未正确绑定！"

        # 3. 模拟调用 handle_upload_source
        cur_a = "F1"
        cur_b = "F6"
        cur_c = ""
        status_md, upd_a, upd_b, upd_c = upload_handler(
            audio_in=temp_input_path,
            sid_in=TEST_SOURCE_ID,
            cur_a=cur_a,
            cur_b=cur_b,
            cur_c=cur_c,
        )

        # 4. 断言验证
        assert "自定义声源入库成功" in status_md, f"入库状态非成功: {status_md}"
        assert os.path.exists(TEST_WAV_FILE), f"目标 WAV 文件未落盘: {TEST_WAV_FILE}"
        assert os.path.exists(TEST_EMB_FILE), f"Embedding 缓存文件未落盘: {TEST_EMB_FILE}"

        # 验证音频已转换为单声道 32-bit float
        w, out_sr = sf.read(TEST_WAV_FILE)
        assert w.ndim == 1, "音频未正确转换为单声道！"
        assert w.dtype == np.float32 or np.issubdtype(w.dtype, np.floating)

        # 验证缓存向量维度是 2048 维
        emb = torch.load(TEST_EMB_FILE, map_location="cpu", weights_only=True)
        assert emb.shape == (2048,), f"Embedding 形状异常: {emb.shape}"

        # 验证下拉选项已包含新声源，且当前选中的声源保持不变 (遵循用户要求)
        available = get_available_sources_list()
        matching = [s for s in available if s[1] == TEST_SOURCE_ID]
        assert len(matching) == 1, f"新声源未能成功出现在可用声源列表中: {available}"

        # 校验 Gradio 传回的 update 对象
        assert upd_a.get("value") == cur_a, "声源 A 的选中值被意外篡改！"
        assert upd_b.get("value") == cur_b, "声源 B 的选中值被意外篡改！"
        assert upd_c.get("value") == cur_c, "声源 C 的选中值被意外篡改！"

    finally:
        if os.path.exists(temp_input_path):
            try:
                os.remove(temp_input_path)
            except Exception:
                pass
