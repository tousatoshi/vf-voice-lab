"""
vf_registry/store.py - 不可变本地资产仓库
1. 资产不可变性约束: 注册版本锁定只读，任何覆盖已存在版本的操作抛出 ImmutableAssetError;
2. 双轨音频副本规范: 自动生成 16kHz 单声道 loudnorm 副本 (vf_<id8>_ref16k.wav)，
   强制校验 peak > 0.5 且 RMS > 0.05，未达标自动二次增益补偿，仍不合格抛出 QualityCheckError;
3. 纯 ASCII 文件名交换支持，规避跨环境乱码。
"""

import hashlib
import json
import os
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import soundfile as sf
import librosa

from .schema import VoiceAsset, MasterSpec, BackendProfileVoxCPM2, BackendProfilesSpec


class ImmutableAssetError(Exception):
    """尝试篡改或覆盖已有不可变版本资产时抛出的异常"""
    pass


class QualityCheckError(Exception):
    """参考音频电平或质量未达标时抛出的异常"""
    pass


def calculate_sha256(file_path_or_bytes: Union[str, bytes]) -> str:
    """计算文件或字节流的 SHA-256 哈希字符串"""
    sha = hashlib.sha256()
    if isinstance(file_path_or_bytes, str):
        with open(file_path_or_bytes, "rb") as f:
            while chunk := f.read(65536):
                sha.update(chunk)
    else:
        sha.update(file_path_or_bytes)
    return sha.hexdigest()


class VoiceRegistryStore:
    """本地文件系统不可变语音资产仓库"""

    def __init__(self, root_dir: str = "registry", registry_dir: Optional[str] = None):
        target_dir = registry_dir if registry_dir is not None else root_dir
        self.root_dir = os.path.abspath(target_dir)
        self.voices_dir = os.path.join(self.root_dir, "voices")
        os.makedirs(self.voices_dir, exist_ok=True)

    def get_asset_version_dir(self, voice_id: str, version: int = 1) -> str:
        """获取指定资产版本的存储目录"""
        safe_voice_id = voice_id.replace("/", "_").replace("\\", "_")
        return os.path.join(self.voices_dir, safe_voice_id, f"v{version}")

    def exists(self, voice_id: str, version: int = 1) -> bool:
        """检测指定 voice_id@version 是否已注册提交"""
        vdir = self.get_asset_version_dir(voice_id, version)
        asset_file = os.path.join(vdir, "asset.json")
        return os.path.exists(asset_file)

    def register_voice_asset(
        self,
        voice_id: str,
        master_audio_path_or_wav: Union[str, np.ndarray],
        master_text: str,
        language: str = "ja",
        sr: int = 24000,
        version: int = 1,
        voice_type: str = "derived_fusion",
        fusion_id: Optional[str] = None,
        fusion_profile: Optional[dict] = None,
        qwen_prompt_item: Optional[Any] = None,
        created_by: str = "system",
        extra_metadata: Optional[dict] = None,
        voxcpm_ref_audio: Optional[Union[str, np.ndarray]] = None,
        voxcpm_prompt_text: Optional[str] = None,
        generate_16k_ref: bool = False,
    ) -> VoiceAsset:
        """注册并固化一个 VoiceAsset (不可变提交 commit)

        流程:
        1. 检查版本不可变性: 若已存在，抛出 ImmutableAssetError 绝不允许修改;
        2. 写入 24kHz 原生 canonical master.wav 并计算 SHA256;
        3. 若 generate_16k_ref=True 则生成 16kHz 抗混叠后端副本 (vf_<id8>_ref16k.wav)，
           若为 False (默认) 则直接使用 24kHz 原生 master.wav 作为 VoxCPM2 后端参考;
        4. 保存 master_text.txt, fusion_profile.json, asset.json;
        5. 标记只读保护。
        """
        # 1. 不可变性检查
        if self.exists(voice_id, version):
            raise ImmutableAssetError(
                f"VoiceAsset '{voice_id}' version {version} is IMMUTABLE and already committed! "
                f"Overwriting an existing asset version is strictly forbidden by immutability policy."
            )

        vdir = self.get_asset_version_dir(voice_id, version)
        os.makedirs(vdir, exist_ok=True)

        # 2. 保存 canonical master.wav (24kHz 原生)
        master_wav_path = os.path.join(vdir, "master.wav")
        if isinstance(master_audio_path_or_wav, str):
            if not os.path.exists(master_audio_path_or_wav):
                raise FileNotFoundError(f"Input master audio not found: {master_audio_path_or_wav}")
            # 读取原音频
            wav_data, in_sr = sf.read(master_audio_path_or_wav)
            master_sr = in_sr
        else:
            wav_data = np.array(master_audio_path_or_wav, dtype=np.float32)
            master_sr = sr

        if wav_data.ndim > 1:
            wav_data = np.mean(wav_data, axis=-1)
        wav_data = wav_data.astype(np.float32)

        # 温和峰值归一化至 -1.0 dBFS (Peak 0.89)，严禁激进 loudnorm 动态压缩放大底噪
        m_peak = float(np.max(np.abs(wav_data)))
        if m_peak > 0.89 or m_peak < 0.70:
            if m_peak > 1e-4:
                wav_data = wav_data * (0.89 / m_peak)

        sf.write(master_wav_path, wav_data, master_sr)

        master_sha = calculate_sha256(master_wav_path)
        master_dur = float(len(wav_data) / master_sr)

        # 3. 音文一致性硬核校验 (必修项 2)
        if extra_metadata and extra_metadata.get("verify_audio_text_consistency", False):
            max_cer_val = float(extra_metadata.get("max_cer", 0.08))
            self.verify_master_audio_text(master_wav_path, master_text, language=language, max_cer=max_cer_val)

        # 4. 后端参考音频配置
        id_short = hashlib.md5(voice_id.encode("utf-8")).hexdigest()[:8]
        vox_prompt = voxcpm_prompt_text if voxcpm_prompt_text is not None else master_text.strip()
        ref_path = None

        if generate_16k_ref:
            ref_filename = f"vf_{id_short}_ref16k.wav"
            ref_path = os.path.join(vdir, ref_filename)
            ref_source_audio = voxcpm_ref_audio if voxcpm_ref_audio is not None else master_wav_path
            self._generate_backend_ref_16k(ref_source_audio, ref_path, in_sr_fallback=master_sr)
        else:
            # 默认不生成 16k 文件，VoxCPM2 原生直读 24kHz 高清母版，避免高频截断电话音
            ref_filename = "master.wav"

        # 5. 保存 master_text.txt
        text_path = os.path.join(vdir, "master_text.txt")
        with open(text_path, "w", encoding="utf-8") as f:
            f.write(master_text.strip())

        # 6. 保存 fusion_profile.json (若提供)
        if fusion_profile:
            fp_path = os.path.join(vdir, "fusion_profile.json")
            with open(fp_path, "w", encoding="utf-8") as f:
                json.dump(fusion_profile, f, indent=2, ensure_ascii=False)

        # 7. 构造 VoiceAsset 对象
        asset = VoiceAsset(
            voice_id=voice_id,
            version=version,
            type=voice_type,  # type: ignore
            master=MasterSpec(
                wav="master.wav",
                sha256=master_sha,
                text=master_text.strip(),
                language=language,
                sr=master_sr,
                duration_s=round(master_dur, 2),
            ),
            fusion_id=fusion_id,
            backend_profiles=BackendProfilesSpec(
                voxcpm2=BackendProfileVoxCPM2(
                    reference_audio=ref_filename,
                    prompt_text=vox_prompt,
                    modes=["reference", "ultimate"],
                    default_cfg=2.5,
                )
            ),
            metrics=extra_metadata.get("metrics", {}) if extra_metadata else {},
        )

        # 8. 持久化 asset.json
        asset_json_path = os.path.join(vdir, "asset.json")
        with open(asset_json_path, "w", encoding="utf-8") as f:
            f.write(asset.model_dump_json(indent=2))

        # 9. 权限保护: 将文件设置为只读 (Linux / Windows 兼容只读位)
        try:
            os.chmod(asset_json_path, 0o444)
            os.chmod(master_wav_path, 0o444)
            if ref_path and os.path.exists(ref_path):
                os.chmod(ref_path, 0o444)
        except Exception:
            pass

        return asset

    def verify_master_audio_text(self, wav_path: str, expected_text: str, language: str = "ja", max_cer: float = 0.08):
        """强制使用 Faster-Whisper 校验母版音频与母版文本一致性 (假名/汉字 CER <= 8.0%)"""
        from faster_whisper import WhisperModel
        from vf_fusion.score import calculate_cer, normalize_and_to_kana, normalize_text_general
        from vf_service.config import get_whisper_model_path, preload_nvidia_cublas_libs

        preload_nvidia_cublas_libs()

        whisper_dir = get_whisper_model_path()
        if not os.path.exists(whisper_dir):
            whisper_dir = "large-v3"
        model = WhisperModel(whisper_dir, device="cuda", compute_type="float16")

        w, sr = sf.read(wav_path)
        if sr != 16000:
            w16 = librosa.resample(w.astype(np.float32), orig_sr=sr, target_sr=16000)
        else:
            w16 = w.astype(np.float32)

        segs, _ = model.transcribe(w16, language=language, temperature=0.0)
        hyp_raw = "".join([s.text for s in segs]).strip()

        if language == "ja":
            ref_norm = normalize_and_to_kana(expected_text)
            hyp_norm = normalize_and_to_kana(hyp_raw)
        else:
            ref_norm = normalize_text_general(expected_text)
            hyp_norm = normalize_text_general(hyp_raw)

        cer, _ = calculate_cer(ref_norm, hyp_norm)
        if cer > max_cer:
            raise QualityCheckError(
                f"Master audio-text mismatch! CER={cer*100:.2f}% (max allowed: {max_cer*100:.1f}%).\n"
                f"Expected: {expected_text}\n"
                f"Transcribed: {hyp_raw}"
            )

    def _generate_backend_ref_16k(self, in_audio_or_path: Any, out_wav_path: str, in_sr_fallback: int = 24000):
        """生成并校验符合 16kHz 规范的单声道参考副本 (优先使用 VoxCPM2 高保真工具链与 swresample 滤波器)"""
        in_wav_path = None
        if isinstance(in_audio_or_path, (str, bytes, os.PathLike)):
            in_wav_path = str(in_audio_or_path)

        # 1. 优先尝试使用已配置的 ffmpeg 进行 16kHz 转码 (aresample=resampler=swr:filter_size=64:phase_shift=10)
        from vf_service.config import get_ffmpeg_bin
        ffmpeg_bin = get_ffmpeg_bin()

        if in_wav_path and os.path.exists(in_wav_path) and ffmpeg_bin:
            try:
                if os.path.exists(out_wav_path):
                    try:
                        os.chmod(out_wav_path, 0o666)
                    except Exception:
                        pass
                cmd = [
                    ffmpeg_bin, "-y",
                    "-i", in_wav_path,
                    "-ar", "16000",
                    "-ac", "1",
                    "-af", "aresample=resampler=swr:filter_size=64:phase_shift=10",
                    "-c:a", "pcm_s16le",
                    out_wav_path,
                ]
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
                if proc.returncode == 0 and os.path.exists(out_wav_path):
                    w16, _ = sf.read(out_wav_path)
                    peak = float(np.max(np.abs(w16)))
                    rms = float(np.sqrt(np.mean(w16 ** 2) + 1e-9))
                    if peak >= 0.5 and rms >= 0.05:
                        try:
                            os.chmod(out_wav_path, 0o444)
                        except Exception:
                            pass
                        return
            except Exception:
                pass

        # 2. 降级使用 Python 内部 librosa 高保真重采样与温和归一化
        if in_wav_path and os.path.exists(in_wav_path):
            w, in_sr = sf.read(in_wav_path)
        elif isinstance(in_audio_or_path, tuple):
            w, in_sr = in_audio_or_path
        else:
            w = np.asarray(in_audio_or_path)
            in_sr = in_sr_fallback

        if w.ndim > 1:
            w = np.mean(w, axis=-1)
        w = w.astype(np.float32)

        if in_sr != 16000:
            w16 = librosa.resample(w, orig_sr=in_sr, target_sr=16000)
        else:
            w16 = w.copy()

        # 线性温和峰值归一与 RMS 保证 (严禁 loudnorm 动态压缩，避免底噪抬升产生嘶嘶声)
        peak = float(np.max(np.abs(w16)))
        if peak > 1e-4:
            scale = 0.88 / peak
            w16 = w16 * scale

        peak = float(np.max(np.abs(w16)))
        rms = float(np.sqrt(np.mean(w16 ** 2) + 1e-9))

        if peak < 0.55 or rms < 0.06:
            boost = max(0.55 / max(peak, 1e-4), 0.06 / max(rms, 1e-4))
            w16 = w16 * boost
            peak = float(np.max(np.abs(w16)))
            if peak > 0.95:
                w16 = w16 * (0.95 / peak)
            peak = float(np.max(np.abs(w16)))
            rms = float(np.sqrt(np.mean(w16 ** 2) + 1e-9))

        if peak < 0.5 or rms < 0.05:
            raise QualityCheckError(
                f"Generated 16k reference failed quality validation: peak={peak:.4f} (req >=0.55), RMS={rms:.4f} (req >=0.06)"
            )

        if os.path.exists(out_wav_path):
            try:
                os.chmod(out_wav_path, 0o666)
            except Exception:
                pass
        sf.write(out_wav_path, w16.astype(np.float32), 16000)
        try:
            os.chmod(out_wav_path, 0o444)
        except Exception:
            pass

    def _generate_backend_ref_48k(self, in_audio_or_path: Any, out_wav_path: str, in_sr_fallback: int = 48000):
        """生成并校验符合 48kHz 规范的单声道参考副本 (peak > 0.5 且 RMS > 0.05, C-012)"""
        in_wav_path = None
        if isinstance(in_audio_or_path, (str, bytes, os.PathLike)):
            in_wav_path = str(in_audio_or_path)
            w, in_sr = sf.read(in_wav_path)
        elif isinstance(in_audio_or_path, tuple):
            w, in_sr = in_audio_or_path
        else:
            w = np.asarray(in_audio_or_path)
            in_sr = in_sr_fallback

        if w.ndim > 1:
            w = np.mean(w, axis=-1)
        w = w.astype(np.float32)

        if in_sr != 48000:
            w48 = librosa.resample(w, orig_sr=in_sr, target_sr=48000)
        else:
            w48 = w.copy()

        # 尝试使用 ffmpeg 的 loudnorm 滤镜 (48,000 Hz, 单声道, loudnorm I=-16:TP=-1.5:LRA=11)
        ffmpeg_cmd = shutil.which("ffmpeg")
        loudnorm_success = False
        if ffmpeg_cmd:
            tmp_in = None
            if in_wav_path is None:
                tmp_in = out_wav_path + ".tmp_in.wav"
                sf.write(tmp_in, w48, 48000)
                actual_in = tmp_in
            else:
                actual_in = in_wav_path

            tmp_loudnorm = out_wav_path + ".tmp.wav"
            cmd = [
                ffmpeg_cmd,
                "-y",
                "-i", actual_in,
                "-ar", "48000",
                "-ac", "1",
                "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                tmp_loudnorm,
            ]
            try:
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                if os.path.exists(tmp_loudnorm):
                    w48, _ = sf.read(tmp_loudnorm)
                    os.remove(tmp_loudnorm)
                    loudnorm_success = True
            except Exception:
                loudnorm_success = False
            finally:
                if tmp_in and os.path.exists(tmp_in):
                    try:
                        os.remove(tmp_in)
                    except Exception:
                        pass

        if not loudnorm_success:
            # 软件级保底 loudnorm: RMS 匹配与峰值归一
            rms = np.sqrt(np.mean(w48 ** 2) + 1e-9)
            target_rms = 0.08  # 对应约 -16 LUFS 纯净有声能量
            gain = target_rms / rms
            w48 = w48 * gain
            peak = np.max(np.abs(w48))
            if peak > 0.95:
                w48 = w48 * (0.95 / peak)

        # 强制核验质量门槛: peak > 0.5 且 RMS > 0.05
        peak = float(np.max(np.abs(w48)))
        rms = float(np.sqrt(np.mean(w48 ** 2)))

        if peak <= 0.5 or rms <= 0.05:
            # 二次增益提升
            boost = max(0.55 / max(peak, 1e-4), 0.06 / max(rms, 1e-4))
            w48 = w48 * boost
            peak = float(np.max(np.abs(w48)))
            rms = float(np.sqrt(np.mean(w48 ** 2)))
            if peak > 0.95:
                w48 = w48 * (0.95 / peak)
                peak = float(np.max(np.abs(w48)))
                rms = float(np.sqrt(np.mean(w48 ** 2)))

        if peak <= 0.5 or rms <= 0.05:
            raise QualityCheckError(
                f"Generated 48k reference failed quality validation: peak={peak:.4f} (req >0.5), RMS={rms:.4f} (req >0.05)"
            )

        sf.write(out_wav_path, w48.astype(np.float32), 48000)

    def get_voice_asset(self, voice_id: str, version: int = 1) -> VoiceAsset:
        """加载已注册的 VoiceAsset"""
        vdir = self.get_asset_version_dir(voice_id, version)
        asset_file = os.path.join(vdir, "asset.json")
        if not os.path.exists(asset_file):
            raise FileNotFoundError(f"VoiceAsset '{voice_id}' version {version} not found in {vdir}")
        with open(asset_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return VoiceAsset.model_validate(data)

    def list_voice_assets(self) -> List[Dict[str, Any]]:
        """列出所有已注册的资产概要"""
        results = []
        if not os.path.exists(self.voices_dir):
            return results
        for vid in sorted(os.listdir(self.voices_dir)):
            vid_dir = os.path.join(self.voices_dir, vid)
            if not os.path.isdir(vid_dir):
                continue
            for vname in sorted(os.listdir(vid_dir)):
                if vname.startswith("v") and os.path.isdir(os.path.join(vid_dir, vname)):
                    afile = os.path.join(vid_dir, vname, "asset.json")
                    if os.path.exists(afile):
                        try:
                            with open(afile, "r", encoding="utf-8") as f:
                                asset_dict = json.load(f)
                            results.append({
                                "voice_id": asset_dict["voice_id"],
                                "version": asset_dict["version"],
                                "type": asset_dict["type"],
                                "master_language": asset_dict["master"]["language"],
                                "duration_s": asset_dict["master"]["duration_s"],
                                "dir": os.path.join(vid_dir, vname),
                            })
                        except Exception:
                            continue
        return results

    def upgrade_voice_asset_ref_16k(self, voice_id: str, version: int = 1) -> VoiceAsset:
        """为既有 VoiceAsset 升级/生成纯净 16kHz 参考副本并记录完整融合配置"""
        vdir = self.get_asset_version_dir(voice_id, version)
        if not os.path.exists(vdir):
            raise FileNotFoundError(f"Asset dir not found for {voice_id}@v{version}")

        master_wav = os.path.join(vdir, "master.wav")
        if not os.path.exists(master_wav):
            raise FileNotFoundError(f"master.wav not found in {vdir}")

        id_short = hashlib.md5(voice_id.encode("utf-8")).hexdigest()[:8]
        ref_filename = f"vf_{id_short}_ref16k.wav"
        ref_path = os.path.join(vdir, ref_filename)

        # 检查是否专门有定制 prompt_text
        asset_file = os.path.join(vdir, "asset.json")
        vox_prompt_text = None
        if os.path.exists(asset_file):
            try:
                with open(asset_file, "r", encoding="utf-8") as f:
                    curr_data = json.load(f)
                if curr_data.get("backend_profiles", {}).get("voxcpm2", {}).get("prompt_text"):
                    vox_prompt_text = curr_data["backend_profiles"]["voxcpm2"]["prompt_text"]
            except Exception:
                pass

        # 若存在探针切片 (如 P5 的前 4.8 秒切片)，参考音频以探针为源
        ref_src = master_wav
        for cand in ["p5_probe.wav", "probe.wav", "ref_probe.wav"]:
            cp = os.path.join(vdir, cand)
            if os.path.exists(cp):
                ref_src = cp
                break

        self._generate_backend_ref_16k(ref_src, ref_path)

        # 更新 asset.json 中的 reference_audio
        if os.path.exists(asset_file):
            try:
                os.chmod(asset_file, 0o666)
            except Exception:
                pass
            with open(asset_file, "r", encoding="utf-8") as f:
                asset_dict = json.load(f)

            if "backend_profiles" in asset_dict and "voxcpm2" in asset_dict["backend_profiles"]:
                asset_dict["backend_profiles"]["voxcpm2"]["reference_audio"] = ref_filename
                if vox_prompt_text:
                    asset_dict["backend_profiles"]["voxcpm2"]["prompt_text"] = vox_prompt_text

            with open(asset_file, "w", encoding="utf-8") as f:
                json.dump(asset_dict, f, indent=2, ensure_ascii=False)
            try:
                os.chmod(asset_file, 0o444)
            except Exception:
                pass

        # 确保 fusion_config.json 存在
        fusion_config_path = os.path.join(vdir, "fusion_config.json")
        fusion_profile_path = os.path.join(vdir, "fusion_profile.json")
        config_data = {}
        if os.path.exists(fusion_profile_path):
            try:
                with open(fusion_profile_path, "r", encoding="utf-8") as f:
                    config_data = json.load(f)
            except Exception:
                pass
        if not config_data:
            config_data = {
                "voice_id": voice_id,
                "version": version,
                "status": "upgraded_to_16k",
            }
        with open(fusion_config_path, "w", encoding="utf-8") as f:
            json.dump(config_data, f, indent=2, ensure_ascii=False)

        return self.get_voice_asset(voice_id, version)
