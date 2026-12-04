"""
vf_backends/base.py - TTS 渲染后端统一抽象基类
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple
import numpy as np

from vf_registry.schema import VoiceAsset


class TTSBackend(ABC):
    """TTS 渲染后端统一抽象"""

    def __init__(self, name: str):
        self.name = name
        self.registered_voices: Dict[str, VoiceAsset] = {}

    def register(self, voice_asset: VoiceAsset):
        """将已注册固化的 VoiceAsset 导入当前后端"""
        self.registered_voices[voice_asset.voice_id] = voice_asset

    @abstractmethod
    def render(
        self,
        voice_id: str,
        text: str,
        lang: str = "ja",
        style: Optional[str] = None,
        mode: str = "reference",
        **kwargs,
    ) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        """执行零样本声音克隆渲染

        Args:
            voice_id: 资产标识
            text: 待合成文本
            lang: 语言代码 (ja / zh / en)
            style: 风格描述标签 (如 撒娇 / 激动 / 低语)
            mode: 克隆模式 (reference / ultimate)
            **kwargs: 后端专属参数 (如 cfg, seed, steps 等)

        Returns:
            audio: 合成音频 float32 单声道数组
            sr: 采样率
            metadata: 推理时间、命令行与后端返回元数据
        """
        pass
