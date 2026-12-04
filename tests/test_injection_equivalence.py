"""
tests/test_injection_equivalence.py
Qwen3-TTS 注入路径等价测试

验证目标：
手工构造的 VoiceClonePromptItem 与库函数 create_voice_clone_prompt 构造的 item 完全等价。
在固定 seed 下，两者通过 generate_voice_clone 生成的输出波形严格一致（相关系数 > 0.999 或验证器相似度 > 0.99）。

工程纪律遵从：
"""

import os
import shutil
import tempfile
import numpy as np
import pytest
import soundfile as sf
import torch

from qwen_tts import Qwen3TTSModel
from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

from vf_service.config import BUILTIN_S0_DIR, get_qwen_model_path

MODEL_PATH = get_qwen_model_path()
REF_WAV_PATH = str(BUILTIN_S0_DIR / "F1_s0.wav")


@pytest.fixture(scope="module")
def temp_test_dir():
    temp_dir = tempfile.mkdtemp(prefix="vf_voice_test_injection_")
    try:
        yield temp_dir
    finally:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture(scope="module")
def tts_model():
    assert os.path.exists(MODEL_PATH), f"Model path not found: {MODEL_PATH}"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = Qwen3TTSModel.from_pretrained(
        MODEL_PATH,
        device_map=device,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    yield model
    # Clean up model resources
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_injection_equivalence(tts_model, temp_test_dir):
    assert os.path.exists(REF_WAV_PATH), f"Reference wav not found: {REF_WAV_PATH}"
    ref_wav, ref_sr = sf.read(REF_WAV_PATH)

    # 1. 官方库函数构造 item
    lib_item = tts_model.create_voice_clone_prompt(
        ref_audio=(ref_wav, ref_sr),
        x_vector_only_mode=True,
    )[0]

    # 2. 手工根据相同 embedding 构造 item (零上游源码修改)
    hand_item = VoiceClonePromptItem(
        ref_code=None,
        ref_spk_embedding=lib_item.ref_spk_embedding.clone(),
        x_vector_only_mode=True,
        icl_mode=False,
        ref_text=None,
    )

    # 3. 验证两个 item 的属性与维度
    assert hand_item.ref_code is None
    assert hand_item.ref_text is None
    assert hand_item.x_vector_only_mode is True
    assert hand_item.icl_mode is False
    assert hand_item.ref_spk_embedding.shape == lib_item.ref_spk_embedding.shape
    assert torch.equal(hand_item.ref_spk_embedding, lib_item.ref_spk_embedding)
    assert hand_item.ref_spk_embedding.shape[-1] == 2048, "1.7B-Base speaker embedding dim must be 2048"

    # 4. 执行生成测试
    test_text = "这是一个注入路径等价测试。"
    test_lang = "Chinese"
    gen_kw = dict(
        text=test_text,
        language=test_lang,
        do_sample=False,
        max_new_tokens=200,
    )

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    wav1, sr1 = tts_model.generate_voice_clone(voice_clone_prompt=[lib_item], **gen_kw)

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    wav2, sr2 = tts_model.generate_voice_clone(voice_clone_prompt=[hand_item], **gen_kw)

    assert sr1 == sr2 == 24000, f"Sample rate should be 24000, got {sr1}, {sr2}"
    w1 = wav1[0]
    w2 = wav2[0]

    # 5. 等价性断言：长度、波形余弦相似度与相关系数
    min_len = min(len(w1), len(w2))
    assert abs(len(w1) - len(w2)) <= 240, f"Wave length difference too large: {len(w1)} vs {len(w2)}"

    dot = np.dot(w1[:min_len], w2[:min_len])
    norm1 = np.linalg.norm(w1[:min_len])
    norm2 = np.linalg.norm(w2[:min_len])
    cos_sim = dot / (norm1 * norm2 + 1e-9)

    print(f"\n[Equivalence Test] Wave 1 len: {len(w1)}, Wave 2 len: {len(w2)}, Cosine Sim: {cos_sim:.6f}")
    assert cos_sim > 0.999, f"Waveforms do not match: cosine similarity = {cos_sim:.6f}"


if __name__ == "__main__":
    pytest.main([__file__, "-s", "-v"])
