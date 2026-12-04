"""
vf_backends/voxcpm_adapter.py - VoxCPM2 CLI 自动化渲染适配器
1. 通过 subprocess 调用 Windows 原生 voxcpm2-cli.exe，路径一律通过 wslpath -w 转换;
2. 交换目录与中间文件一律严格保证纯 ASCII 文件名，规避跨环境路径乱码;
3. 长文本自动切段保护 (§4.3 指南约束): 超过 45 字自动按标点切分，单句调用后以 10ms 静音拼接;
4. 双克隆模式路由:
   - reference 模式: -r <master_ref_16k.wav>，style 非空时自动冠以括号风格指令（style）text;
   - ultimate 模式: --prompt-wav <ref_wav> --prompt-text <master_text>，自动剥离任何括号指令 (平静场景专用);
5. 显存串行管控: 调用前后清理 PyTorch CUDA 显存缓存，退出码非零明确报错。
"""

import os
import re
import shutil
import subprocess
import time
import hashlib
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import soundfile as sf
import sys

from .base import TTSBackend
from vf_registry.schema import VoiceAsset
from vf_registry.store import calculate_sha256
from vf_registry.audit import AuditLogger
from vf_service.config import (
    get_voxcpm2_acoustic_model_path,
    get_voxcpm2_base_model_path,
    get_voxcpm2_cli_path,
)


def wsl_to_win_path(wsl_path: str) -> str:
    """将 WSL 路径转换为 Windows 路径 (如 /mnt/c/foo -> C:\\foo)"""
    p = str(wsl_path).strip()
    # 1. 若已经是 Windows 盘符绝对路径 (如 C:\ 或 C:/)
    if len(p) >= 2 and p[1] == ":" and p[0].isalpha():
        return p.replace("/", "\\")

    # 2. 若是形如 /mnt/c/... 的 WSL 挂载路径
    if p.startswith("/mnt/") and len(p) > 6 and p[6] == "/":
        drive = p[5].upper()
        win_tail = p[7:].replace("/", "\\")
        return f"{drive}:\\{win_tail}"

    # 3. 相对路径或其它 Unix 路径转换
    abs_p = os.path.abspath(p)
    try:
        res = subprocess.run(["wslpath", "-w", abs_p], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        if abs_p.startswith("/mnt/"):
            parts = abs_p.split("/")
            drive = parts[2].upper()
            win_tail = "\\".join(parts[3:])
            return f"{drive}:\\{win_tail}"
        return abs_p.replace("/", "\\")


def split_text_for_voxcpm(text: str, max_chars: int = 45) -> List[str]:
    """长文本智能切段保护 (单句 <= 45 字, 方案 §4.3 与使用指南约束)"""
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    # 按标点 (中日全角与半角：句号、问号、叹号、逗号、顿号、分号、换行) 切分
    delimiters = r"([。！？\?!；;，,、…\n]+)"
    tokens = re.split(delimiters, text)

    sentences = []
    current = ""
    for part in tokens:
        if not part:
            continue
        if len(current) + len(part) <= max_chars:
            current += part
        else:
            if current.strip():
                sentences.append(current.strip())
                current = ""
            if len(part) <= max_chars:
                current = part
            else:
                for k in range(0, len(part), max_chars):
                    sub = part[k : k + max_chars]
                    if len(sub) == max_chars:
                        sentences.append(sub.strip())
                    else:
                        current = sub

    if current.strip():
        sentences.append(current.strip())

    return sentences if sentences else [text]


class VoxCPMCliAdapter(TTSBackend):
    """VoxCPM2 CLI 原生集成适配器"""

    def __init__(
        self,
        cli_path: Optional[str] = None,
        base_model_path: Optional[str] = None,
        acoustic_model_path: Optional[str] = None,
        exchange_dir: str = "renders/tmp_exchange",
        audit_logger: Optional[AuditLogger] = None,
    ):
        super().__init__(name="voxcpm2")
        resolved_cli = cli_path or get_voxcpm2_cli_path()
        resolved_base = base_model_path or get_voxcpm2_base_model_path()
        resolved_acoust = acoustic_model_path or get_voxcpm2_acoustic_model_path()

        if not resolved_cli or not os.path.isfile(resolved_cli):
            raise FileNotFoundError(
                f"voxcpm2-cli.exe not found at: '{resolved_cli}'. "
                "Please set VOXCPM2_CLI_PATH in .env or switch to Qwen3-TTS ICL backend."
            )
        if not resolved_base or not os.path.isfile(resolved_base):
            raise FileNotFoundError(f"BaseLM GGUF not found at: '{resolved_base}'")
        if not resolved_acoust or not os.path.isfile(resolved_acoust):
            raise FileNotFoundError(f"Acoustic GGUF not found at: '{resolved_acoust}'")

        self.cli_path = os.path.abspath(resolved_cli)
        self.base_model = os.path.abspath(resolved_base)
        self.acoustic_model = os.path.abspath(resolved_acoust)
        self.exchange_dir = os.path.abspath(exchange_dir)
        os.makedirs(self.exchange_dir, exist_ok=True)
        self.audit_logger = audit_logger or AuditLogger()

    def render(
        self,
        voice_id: str,
        text: str,
        lang: str = "ja",
        style: Optional[str] = None,
        mode: str = "reference",
        cfg: float = 2.5,
        seed: int = 42,
        steps: int = 200,
        timesteps: int = 10,
        temperature: float = 1.0,
        use_cpu: bool = False,
        ref_audio_path: Optional[str] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, int, Dict[str, Any]]:
        """执行零样本声音克隆渲染"""
        # 1. 显存串行保护: 若已加载 PyTorch 则清理显存，未加载则绝不触碰 CUDA 驱动
        if "torch" in sys.modules:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        voice_asset = self.registered_voices.get(voice_id)
        reg_dir = kwargs.get("registry_dir", "registry")
        if not voice_asset:
            try:
                from vf_registry.store import VoiceRegistryStore
                rstore = VoiceRegistryStore(root_dir=reg_dir)
                voice_asset = rstore.get_voice_asset(voice_id)
                if voice_asset:
                    self.registered_voices[voice_id] = voice_asset
            except Exception:
                pass

        if not voice_asset:
            raise KeyError(f"VoiceAsset '{voice_id}' not registered in VoxCPMCliAdapter! Register it first.")

        # 获取后端专属参考音频路径
        vox_prof = voice_asset.backend_profiles.voxcpm2
        if not vox_prof or not vox_prof.reference_audio:
            raise ValueError(f"VoiceAsset '{voice_id}' lacks voxcpm2 backend profile reference_audio")

        # 优先使用显式指定的 ref_audio_path (例如 24kHz 原生高清母版)
        if ref_audio_path and os.path.exists(ref_audio_path):
            ref_local_path = ref_audio_path
        else:
            safe_vid = voice_id.replace("/", "_").replace("\\", "_")
            v_base_dir = os.path.join(reg_dir, "voices", safe_vid, f"v{voice_asset.version}")
            ref_local_path = os.path.join(v_base_dir, vox_prof.reference_audio)
            if not os.path.exists(ref_local_path):
                # 兼容查找
                if os.path.exists(os.path.join(v_base_dir, "master.wav")):
                    ref_local_path = os.path.join(v_base_dir, "master.wav")
                else:
                    alt_48k = os.path.join(v_base_dir, f"vf_{hashlib.md5(voice_id.encode('utf-8')).hexdigest()[:8]}_ref48k.wav")
                    if os.path.exists(alt_48k):
                        ref_local_path = alt_48k
                    else:
                        raise FileNotFoundError(f"Reference audio not found at: {ref_local_path}")

        prompt_text = vox_prof.prompt_text or voice_asset.master.text


        # 2. 长文本自动切段判定
        segments = split_text_for_voxcpm(text, max_chars=45)
        segment_audios = []
        executed_commands = []
        total_cli_time = 0.0
        detected_sr = 48000

        for seg_idx, seg_text in enumerate(segments):
            # 格式化单句 prompt
            mode_lower = mode.lower()
            if mode_lower == "ultimate":
                # ultimate 模式: 剥离括号指令
                clean_text = re.sub(r"^[（\(].*?[）\)]", "", seg_text).strip()
                final_text = clean_text
            else:
                # reference 模式: 若有 style 且原文本未带括号，冠以括号风格指令
                if style and not (seg_text.startswith("（") or seg_text.startswith("(")):
                    final_text = f"（{style}）{seg_text}"
                else:
                    final_text = seg_text

            # 估算子句预期时长 (日语/中文按 4.5~5.5 字/秒，英文按 3 词/秒)
            pure_chars = re.sub(r"[^\w]", "", final_text)
            if lang == "en":
                exp_dur = max(1.5, len(final_text.split()) / 2.6)
            else:
                exp_dur = max(1.5, len(pure_chars) / 4.8)

            # 3. 构造纯 ASCII 临时输出文件路径并执行带跑飞护栏的重试循环
            import uuid
            max_retries = 3
            seg_audio_final = None

            for retry in range(max_retries + 1):
                cur_seed = int(seed) + seg_idx + (101 * retry)
                seg_out_name = f"out_{uuid.uuid4().hex[:12]}_{seg_idx}_r{retry}.wav"
                seg_out_path = os.path.join(self.exchange_dir, seg_out_name)
                if os.path.exists(seg_out_path):
                    try:
                        os.chmod(seg_out_path, 0o666)
                        os.remove(seg_out_path)
                    except Exception:
                        pass

                # 4. 组装 Windows 路径命令行
                win_cli = wsl_to_win_path(self.cli_path)
                exec_path = self.cli_path if os.name != "nt" else win_cli
                win_base = wsl_to_win_path(self.base_model)
                win_acoust = wsl_to_win_path(self.acoustic_model)
                win_ref = wsl_to_win_path(ref_local_path)
                win_out = wsl_to_win_path(seg_out_path)

                cmd = [
                    exec_path,
                    "-t", final_text,
                    "-o", win_out,
                    "--cfg", str(float(cfg)),
                    "--seed", str(cur_seed),
                    "--steps", str(int(steps)),
                    "--timesteps", str(int(timesteps)),
                    "--temperature", str(float(temperature)),
                ]

                if mode_lower == "ultimate":
                    cmd.extend(["--prompt-wav", win_ref, "--prompt-text", prompt_text])
                else:
                    cmd.extend(["-r", win_ref])

                if use_cpu:
                    cmd.append("--cpu")

                cmd.extend([win_base, win_acoust])

                cmd_str = " ".join(cmd)
                executed_commands.append(cmd_str)
                t0 = time.time()
                print(f"[VoxCPM2-CLI] 正在合成第 {seg_idx+1}/{len(segments)} 段 (字数: {len(seg_text)}, cfg: {cfg:.1f})...")
                try:
                    proc = subprocess.run(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=180,
                    )
                except Exception as e:
                    self.audit_logger.log_event(
                        action="RENDER_FAIL",
                        voice_id=voice_id,
                        version=voice_asset.version,
                        command_line=cmd_str,
                        details={"error": str(e), "text_segment": final_text, "retry": retry},
                    )
                    print(f"[VoxCPM2-CLI] ❌ 底层进程执行异常: {e}")
                    raise RuntimeError(f"VoxCPM2 CLI execution error: {e}")

                elapsed = time.time() - t0
                total_cli_time += elapsed

                if proc.returncode != 0:
                    err_msg = proc.stderr.strip() or proc.stdout.strip()
                    print(f"[VoxCPM2-CLI] ❌ 合成失败 (exit code: {proc.returncode}):\n{err_msg}")
                    self.audit_logger.log_event(
                        action="RENDER_FAIL",
                        voice_id=voice_id,
                        version=voice_asset.version,
                        command_line=cmd_str,
                        details={"returncode": proc.returncode, "stderr": err_msg, "retry": retry},
                    )
                    raise RuntimeError(f"VoxCPM2 CLI failed with exit code {proc.returncode}: {err_msg}")

                if not os.path.exists(seg_out_path):
                    raise FileNotFoundError(f"VoxCPM2 CLI output missing: {seg_out_path}")

                # 读取子句音频并校验 48,000 Hz 原生采样率
                sub_w, sub_sr = sf.read(seg_out_path)
                assert sub_sr == 48000, f"Expected 48000Hz from voxcpm2-cli, got {sub_sr}"
                detected_sr = sub_sr

                if sub_w.ndim > 1:
                    sub_w = np.mean(sub_w, axis=-1)
                sub_w = sub_w.astype(np.float32)

                try:
                    os.remove(seg_out_path)
                except Exception:
                    pass

                seg_dur = len(sub_w) / detected_sr
                print(f"[VoxCPM2-CLI] 第 {seg_idx+1}/{len(segments)} 段合成完毕 (耗时: {elapsed:.2f}s, 音频时长: {seg_dur:.2f}s)")

                # 必修项 3 跑飞护栏判定: seg_dur > max(14.0, exp_dur * 2.2) 或 seg_dur < 1.2s
                max_allowed_dur = max(14.0, exp_dur * 2.2)
                if (seg_dur > max_allowed_dur or seg_dur < 1.2) and retry < max_retries:
                    self.audit_logger.log_event(
                        action="RENDER_RETRY_GUARDRAIL",
                        voice_id=voice_id,
                        version=voice_asset.version,
                        details={
                            "reason": f"Duration anomaly: {seg_dur:.2f}s (exp: {exp_dur:.2f}s, max: {max_allowed_dur:.2f}s)",
                            "retry": retry,
                            "failed_seed": cur_seed,
                            "next_seed": cur_seed + 101,
                        },
                    )
                    continue

                seg_audio_final = sub_w
                break

            if seg_audio_final is None:
                raise RuntimeError(f"VoxCPM2 render failed after {max_retries} retries due to runaway duration")

            segment_audios.append(seg_audio_final)

        # 5. 拼接子句音频并在段间插入 10ms 静音 (GUI 默认静音时长，严格采用 48,000 Hz)
        sr = detected_sr
        silence_samples = int(0.010 * sr)
        silence = np.zeros(silence_samples, dtype=np.float32)

        pieces = []
        for i, piece in enumerate(segment_audios):
            pieces.append(piece)
            if i < len(segment_audios) - 1:
                pieces.append(silence)

        concat_audio = np.concatenate(pieces, axis=0) if pieces else np.zeros(0, dtype=np.float32)

        # 6. 审计留痕
        cli_cmd_full = "\n".join(executed_commands) if 'executed_commands' in locals() and executed_commands else ""
        meta = {
            "backend": "voxcpm2",
            "voice_id": voice_id,
            "mode": mode,
            "style": style,
            "cfg": cfg,
            "seed": seed,
            "num_segments": len(segments),
            "total_elapsed_s": round(total_cli_time, 3),
            "audio_duration_s": round(len(concat_audio) / sr, 2),
            "rtf": round(total_cli_time / (len(concat_audio) / sr), 3) if len(concat_audio) > 0 else 0.0,
            "sample_rate": sr,
            "cli_command": cli_cmd_full,
        }

        self.audit_logger.log_event(
            action="RENDER_SUCCESS",
            voice_id=voice_id,
            version=voice_asset.version,
            details=meta,
        )

        return concat_audio, sr, meta
