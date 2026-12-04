"""
vf_backends/qwen_adapter.py - Qwen3-TTS 同源对照渲染适配器
使用注册资产中固化的 master 音频与已知文本进行 ICL 零样本克隆渲染，作为对照后端
"""

import os
from typing import Any, Dict, Optional, Tuple
import numpy as np
import soundfile as sf
import torch

from .base import TTSBackend
from vf_registry.schema import VoiceAsset
from vf_fusion.qwen_engine import QwenFusionEngine
from vf_service.config import get_qwen_model_path


class QwenAdapter(TTSBackend):
    """Qwen3-TTS 自动化对照后端适配器"""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda:0",
    ):
        super().__init__(name="qwen")
        self.model_path = model_path or get_qwen_model_path()
        self.device = device if torch.cuda.is_available() else "cpu"
        self._engine: Optional[QwenFusionEngine] = None

    @property
    def engine(self) -> QwenFusionEngine:
        if self._engine is None:
            self._engine = QwenFusionEngine(model_path=self.model_path, device=self.device)
        return self._engine

    def render(
        self,
        voice_id: str,
        text: str,
        lang: str = "ja",
        style: Optional[str] = None,
        mode: str = "reference",
        seed: int = 42,
        spk_embedding: Optional[torch.Tensor] = None,
        fused_embedding: Optional[torch.Tensor] = None,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.05,
        max_new_tokens: Optional[int] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        """使用已注册母版进行语音合成 (严格遵循 QwenFusionEngine 接口契约)

        模式路由:
        1. 若 mode == "vector":
           调用 QwenFusionEngine.generate (纯向量 x-vector-only 模式);
        2. 若为 ICL 模式 (默认 "reference" 或 "icl"):
           调用 QwenFusionEngine.generate_bootstrapped_icl (自举 ICL 提质推理)，
           以注册资产的 master.wav 和 master.text 作为 m0_audio/m0_text，
           目标文本为 m1_text=text。
        """
        voice_asset = self.registered_voices.get(voice_id)
        if not voice_asset:
            raise KeyError(f"VoiceAsset '{voice_id}' not registered in QwenAdapter!")

        safe_vid = voice_id.replace("/", "_").replace("\\", "_")
        master_path = os.path.join("registry/voices", safe_vid, f"v{voice_asset.version}", "master.wav")
        if not os.path.exists(master_path):
            raise FileNotFoundError(f"Master audio not found at: {master_path}")

        m_wav, m_sr = sf.read(master_path)
        m_text = voice_asset.master.text

        # 确定说话人嵌入向量
        target_emb = fused_embedding if fused_embedding is not None else spk_embedding

        if mode.lower() == "vector":
            if target_emb is None:
                raise ValueError("mode='vector' requires spk_embedding or fused_embedding to be provided.")
            wav_out, sr_out, meta = self.engine.generate(
                text=text,
                spk_embedding=target_emb,
                lang=lang,
                seed=seed,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                max_new_tokens=max_new_tokens,
            )
        else:
            # ICL 参考克隆模式: 调用 generate_bootstrapped_icl
            if target_emb is None:
                # 若未提供显式融合向量，从参考音频中提取基准说话人向量
                prompt_items = self.engine.tts.create_voice_clone_prompt(
                    ref_audio=(m_wav, m_sr),
                    ref_text=m_text,
                    x_vector_only_mode=False,
                )
                if not prompt_items or prompt_items[0].ref_spk_embedding is None:
                    raise RuntimeError("Failed to extract reference speaker embedding for ICL clone")
                target_emb = prompt_items[0].ref_spk_embedding

            wav_out, sr_out, meta, _ = self.engine.generate_bootstrapped_icl(
                m0_audio=m_wav,
                m0_sr=m_sr,
                m0_text=m_text,
                m1_text=text,
                fused_embedding=target_emb,
                lang=lang,
                seed=seed,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )

        meta["backend"] = "qwen"
        meta["voice_id"] = voice_id
        meta["mode"] = mode
        return wav_out, sr_out, meta
