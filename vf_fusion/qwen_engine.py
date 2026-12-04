"""
vf_fusion/qwen_engine.py - Qwen3-TTS 融合向量注入与分句安全推理引擎
1. 封装 VoiceClonePromptItem 手工构造注入与分语言动态 EOS 护栏
2. 落实长母版按句生成 + 250ms 静音拼接 (generate_segmented)，消除整段生成的 EOS 延迟风险并赋能 M3 跨句一致性评测
"""

import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import soundfile as sf

try:
    import transformers
    transformers.logging.set_verbosity_error()
except Exception:
    pass

from .master_text import estimate_expected_duration, calculate_max_new_tokens
from vf_service.config import get_qwen_model_path


class QwenFusionEngine:
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.model_path = model_path or get_qwen_model_path()
        self.device = device
        self.dtype = dtype
        self.tts = None
        self._is_on_cpu = False
        self._load_model()

    def _load_model(self):
        from qwen_tts import Qwen3TTSModel
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Qwen3-TTS model not found at {self.model_path}. "
                "Please run 'python scripts/download_models.py' or set QWEN_TTS_MODEL_PATH in .env."
            )

        print(f"[QwenFusionEngine] 加载模型: {self.model_path} -> {self.device}")
        t0 = time.time()
        self.tts = Qwen3TTSModel.from_pretrained(
            self.model_path,
            device_map=self.device,
            dtype=self.dtype,
            local_files_only=True,
        )
        if hasattr(self.tts.model, "speech_tokenizer") and hasattr(self.tts.model.speech_tokenizer, "model"):
            self.tts.model.speech_tokenizer.model.to(self.device)
        if hasattr(self.tts.model, "config") and hasattr(self.tts.model.config, "pad_token_id"):
            if self.tts.model.config.pad_token_id is None and hasattr(self.tts.model.config, "eos_token_id"):
                self.tts.model.config.pad_token_id = self.tts.model.config.eos_token_id
        self._is_on_cpu = False
        print(f"[QwenFusionEngine] 模型加载完成，耗时 {time.time() - t0:.2f}s")

    def offload_to_cpu(self):
        """将 Qwen 模型显存卸载到 CPU 内存，释放 4.2GB 显存给外部 TTS 渲染后端 (VoxCPM2)"""
        if self.tts is not None and hasattr(self.tts, "model") and not self._is_on_cpu:
            try:
                self.tts.model.to("cpu")
                if hasattr(self.tts.model, "speech_tokenizer") and hasattr(self.tts.model.speech_tokenizer, "model"):
                    self.tts.model.speech_tokenizer.model.to("cpu")
                self._is_on_cpu = True
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as e:
                print(f"[QwenFusionEngine] offload_to_cpu 异常: {e}")

    def load_to_gpu(self):
        """将 Qwen 模型从 CPU 内存加载回 GPU 显存 (耗时约 0.2s)"""
        if self.tts is not None and hasattr(self.tts, "model") and self._is_on_cpu:
            print("[ModelScheduler] 🔄 正在切换至 Qwen3-TTS 后端：将 Qwen3-TTS 模型加载/恢复至 GPU (cuda:0)...")
            t0 = time.time()
            try:
                self.tts.model.to(self.device)
                if hasattr(self.tts.model, "speech_tokenizer") and hasattr(self.tts.model.speech_tokenizer, "model"):
                    self.tts.model.speech_tokenizer.model.to(self.device)
                self._is_on_cpu = False
                dt = time.time() - t0
                mem_mb = (torch.cuda.memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0
                print(f"[ModelScheduler] ✅ Qwen3-TTS 已就绪 (耗时 {dt:.2f}s，当前显存占用: {mem_mb:.2f} MB)，开始生成...")
            except Exception as e:
                print(f"[QwenFusionEngine] load_to_gpu 异常: {e}")

    def generate(
        self,
        text: str,
        spk_embedding: torch.Tensor,
        lang: str = "ja",
        seed: int = 42,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.05,
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, Dict[str, Union[float, str, bool]]]:
        """单段音频生成 (使用显式 speaker embedding 经 x-vector-only 模式)"""
        self.load_to_gpu()
        from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

        lang_map = {
            "ja": "Japanese",
            "zh": "Chinese",
            "en": "English",
        }
        full_lang = lang_map.get(lang.lower(), "Japanese")

        expected_dur_s = estimate_expected_duration(text, lang=lang)
        if max_new_tokens is None:
            max_tokens = calculate_max_new_tokens(text, lang=lang, guard_ratio=1.8, fps=12.0)
            max_tokens = min(450, max(60, max_tokens))
        else:
            max_tokens = max_new_tokens

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        spk_tensor = spk_embedding.to(device=self.device, dtype=self.dtype).squeeze()

        prompt_item = VoiceClonePromptItem(
            ref_code=None,
            ref_spk_embedding=spk_tensor,
            x_vector_only_mode=True,
            icl_mode=False,
            ref_text=None,
        )

        t0 = time.time()
        out = self.tts.generate_voice_clone(
            text=text,
            language=full_lang,
            voice_clone_prompt=[prompt_item],
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            max_new_tokens=max_tokens,
        )
        infer_time = time.time() - t0

        if isinstance(out, tuple):
            audio_data, sr = out
        else:
            audio_data, sr = out[0], 24000

        if isinstance(audio_data, list):
            audio_data = audio_data[0]

        if isinstance(audio_data, torch.Tensor):
            audio_data = audio_data.detach().cpu().numpy()

        actual_dur_s = len(audio_data) / sr
        rtf = infer_time / actual_dur_s if actual_dur_s > 0 else 0.0
        dur_ratio = actual_dur_s / expected_dur_s if expected_dur_s > 0 else 1.0

        eos_truncated = dur_ratio > 1.8 or dur_ratio < 0.4
        eos_status = "TRUNCATED" if eos_truncated else "NORMAL"

        metadata = {
            "lang": lang,
            "seed": seed,
            "expected_dur_s": float(expected_dur_s),
            "actual_dur_s": float(actual_dur_s),
            "dur_ratio": float(dur_ratio),
            "max_new_tokens": max_tokens,
            "infer_time_s": float(infer_time),
            "rtf": float(rtf),
            "eos_status": eos_status,
            "eos_success": not eos_truncated,
        }

        return audio_data, sr, metadata

    def generate_segmented(
        self,
        text: str,
        spk_embedding: torch.Tensor,
        lang: str = "ja",
        silence_ms: float = 250.0,
        seed: int = 42,
        **gen_kwargs,
    ) -> Tuple[np.ndarray, int, List[np.ndarray], Dict[str, Any]]:
        """长母版按句生成 + 250ms 静音拼接

        Returns:
            concatenated_audio: (T_total,) 拼接后的完整母版音频
            sr: 采样率 (24000)
            segments: [seg_1, seg_2, ...] 各单句音频列表 (供 M3 跨句一致性直接计算)
            metadata: 综合指标元数据
        """
        # 正则切分句子: 按句号、感叹号、问号切分但保留标点
        raw_sentences = re.split(r"([。！？\?!])", text)
        sentences = []
        for i in range(0, len(raw_sentences) - 1, 2):
            s = (raw_sentences[i] + raw_sentences[i + 1]).strip()
            if s:
                sentences.append(s)
        if len(raw_sentences) % 2 == 1 and raw_sentences[-1].strip():
            sentences.append(raw_sentences[-1].strip())

        if not sentences:
            sentences = [text]

        segment_audios = []
        seg_metas = []
        total_infer_time = 0.0

        for idx, sentence in enumerate(sentences):
            # 每句采用不同 seed 变体或保持一致 seed
            seg_wav, sr, meta = self.generate(
                text=sentence,
                spk_embedding=spk_embedding,
                lang=lang,
                seed=seed + idx,
                **gen_kwargs,
            )
            segment_audios.append(seg_wav)
            seg_metas.append(meta)
            total_infer_time += meta["infer_time_s"]

        # 拼接并在句间插入 250ms 静音
        silence_samples = int((silence_ms / 1000.0) * sr)
        silence = np.zeros(silence_samples, dtype=np.float32)

        pieces = []
        for i, seg in enumerate(segment_audios):
            pieces.append(seg)
            if i < len(segment_audios) - 1:
                pieces.append(silence)

        concat_audio = np.concatenate(pieces)
        actual_total_dur = len(concat_audio) / sr
        expected_total_dur = estimate_expected_duration(text, lang=lang)

        summary_meta = {
            "lang": lang,
            "seed": seed,
            "sentence_count": len(sentences),
            "sentences": sentences,
            "expected_dur_s": float(expected_total_dur),
            "actual_dur_s": float(actual_total_dur),
            "dur_ratio": float(actual_total_dur / expected_total_dur) if expected_total_dur > 0 else 1.0,
            "total_infer_time_s": float(total_infer_time),
            "rtf": float(total_infer_time / actual_total_dur) if actual_total_dur > 0 else 0.0,
            "eos_status": "NORMAL" if all(m["eos_status"] == "NORMAL" for m in seg_metas) else "TRUNCATED",
            "segments_metadata": seg_metas,
        }

        return concat_audio, sr, segment_audios, summary_meta

    def generate_bootstrapped_icl(
        self,
        m0_audio: np.ndarray,
        m0_sr: int,
        m0_text: str,
        m1_text: str,
        fused_embedding: torch.Tensor,
        lang: str = "ja",
        seed: int = 42,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.05,
    ) -> Tuple[np.ndarray, int, Dict[str, Any], Any]:
        """自举 ICL 提质推理

        将 M0 (及其标准已知文本) 作为 ICL 真实参考输入构建 prompt item，
        将 ref_spk_embedding 覆盖为融合向量 e_fused，再用另一段母版文本生成 M1 音频。

        Returns:
            m1_audio: 生成的 M1 音频 (numpy array)
            sr: 采样率 (24000)
            meta: 推理与耗时元数据
            qwen_prompt_item: 可序列化或复用的 VoiceClonePromptItem
        """
        lang_map = {
            "ja": "Japanese",
            "zh": "Chinese",
            "en": "English",
        }
        full_lang = lang_map.get(lang.lower(), "Japanese")
        self.load_to_gpu()

        # 1. 确保 m0 音频格式正确 (float32, 单声道)
        if m0_audio.ndim > 1:
            m0_audio = np.mean(m0_audio, axis=-1)
        m0_audio = m0_audio.astype(np.float32)

        # 2. 调用 Qwen 的 create_voice_clone_prompt 构建 ICL prompt
        prompt_items = self.tts.create_voice_clone_prompt(
            ref_audio=(m0_audio, m0_sr),
            ref_text=m0_text,
            x_vector_only_mode=False,
        )
        if not prompt_items:
            raise RuntimeError("Failed to create voice clone prompt for M0")

        item = prompt_items[0]

        # 3. 覆写 ref_spk_embedding 为融合向量 (方案 §5.4 核心武器)
        target_dtype = item.ref_spk_embedding.dtype if item.ref_spk_embedding is not None else self.dtype
        target_device = item.ref_spk_embedding.device if item.ref_spk_embedding is not None else self.device
        item.ref_spk_embedding = fused_embedding.to(dtype=target_dtype, device=target_device).squeeze()

        # 4. 计算预期时长与 token 护栏
        expected_dur = estimate_expected_duration(m1_text, lang=lang)
        max_tokens = calculate_max_new_tokens(m1_text, lang=lang, guard_ratio=1.8, fps=12.0)
        max_tokens = min(450, max(60, max_tokens))

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        t0 = time.time()
        out = self.tts.generate_voice_clone(
            text=m1_text,
            language=full_lang,
            voice_clone_prompt=[item],
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            max_new_tokens=max_tokens,
        )
        infer_time = time.time() - t0

        if isinstance(out, tuple):
            audio_data, sr = out
        else:
            audio_data, sr = out[0], 24000

        if isinstance(audio_data, list):
            audio_data = audio_data[0]
        if isinstance(audio_data, torch.Tensor):
            audio_data = audio_data.detach().cpu().numpy()

        actual_dur = len(audio_data) / sr
        rtf = infer_time / actual_dur if actual_dur > 0 else 0.0

        meta = {
            "mode": "bootstrapped_icl",
            "lang": lang,
            "seed": seed,
            "expected_dur_s": float(expected_dur),
            "actual_dur_s": float(actual_dur),
            "dur_ratio": float(actual_dur / expected_dur) if expected_dur > 0 else 1.0,
            "infer_time_s": float(infer_time),
            "rtf": float(rtf),
            "eos_status": "NORMAL" if 0.5 <= (actual_dur / expected_dur) <= 1.8 else "TRUNCATED",
        }

        return audio_data, sr, meta, item

    def generate_with_voice_asset(
        self,
        voice_asset: Any,
        text: str,
        lang: str = "ja",
        seed: int = 42,
        master_wav_path: Optional[str] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        """基于已固化的 VoiceAsset 渲染音频 (Qwen 原生 ICL / 向量模式)"""
        self.load_to_gpu()
        if master_wav_path and os.path.exists(master_wav_path):
            m_wav, m_sr = sf.read(master_wav_path)
            if m_wav.ndim > 1:
                m_wav = np.mean(m_wav, axis=-1)
            items = self.tts.create_voice_clone_prompt(
                ref_audio=(m_wav.astype(np.float32), m_sr),
                ref_text=voice_asset.master.text,
                x_vector_only_mode=False,
            )
            lang_map = {"ja": "Japanese", "zh": "Chinese", "en": "English"}
            full_lang = lang_map.get(lang.lower(), "Japanese")
            t0 = time.time()
            out = self.tts.generate_voice_clone(
                text=text,
                language=full_lang,
                voice_clone_prompt=items,
                seed=seed,
                **kwargs,
            )
            dur_infer = time.time() - t0
            audio_data, sr = out if isinstance(out, tuple) else (out[0], 24000)
            if isinstance(audio_data, list):
                audio_data = audio_data[0]
            if isinstance(audio_data, torch.Tensor):
                audio_data = audio_data.detach().cpu().numpy()
            return audio_data, sr, {"infer_time_s": dur_infer, "mode": "qwen_voice_asset"}
        else:
            raise FileNotFoundError(f"Master wav not found at: {master_wav_path}")


