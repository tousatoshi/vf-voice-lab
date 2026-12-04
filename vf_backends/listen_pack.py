"""
vf_backends/listen_pack.py - 负责人手动试听包生成器与导入器
为每个 voice_id 在 packs/<voice_id>/ 下生成双击可运行的 Windows 批处理与盲听评分表
"""

import csv
import os
import shutil
from typing import Dict, List, Optional
import soundfile as sf

from vf_registry.schema import VoiceAsset
from .voxcpm_adapter import wsl_to_win_path


# 固定版本化场景集
STANDARD_SCENARIOS = [
    {
        "id": "ja_calm_1",
        "name": "日语平静 1",
        "lang": "ja",
        "style": None,
        "text": "本日は晴天に恵まれ、穏やかな陽射しが街全体を優しく包み込んでいます。",
        "modes": ["reference", "ultimate"],
    },
    {
        "id": "ja_calm_2",
        "name": "日语平静 2",
        "lang": "ja",
        "style": None,
        "text": "図書館の片隅で古い書物を紐解くと、先人たちの深い思索が静かに伝わってきます。",
        "modes": ["reference", "ultimate"],
    },
    {
        "id": "ja_coquettish_1",
        "name": "日语撒娇 1",
        "lang": "ja",
        "style": "甘え声",
        "text": "ねえ、もうちょっとだけ一緒にいてくれない？お願い、寂しいんだもん。",
        "modes": ["reference"],
    },
    {
        "id": "ja_coquettish_2",
        "name": "日语撒娇 2",
        "lang": "ja",
        "style": "甘え声",
        "text": "今日はずっと頑張ったんだから、頭なでて褒めてくれたっていいでしょ？",
        "modes": ["reference"],
    },
    {
        "id": "ja_excited_1",
        "name": "日语激动 1",
        "lang": "ja",
        "style": "興奮して",
        "text": "すごい、信じられない！ついに私たちの長年の夢が現実になったんだよ！",
        "modes": ["reference"],
    },
    {
        "id": "ja_excited_2",
        "name": "日语激动 2",
        "lang": "ja",
        "style": "興奮して",
        "text": "見て、あの光の演出！こんなに胸が高鳴る景色、今まで一度も見たことない！",
        "modes": ["reference"],
    },
    {
        "id": "ja_whisper_1",
        "name": "日语低语 1",
        "lang": "ja",
        "style": "囁き声",
        "text": "静かにして、誰かがこっちに近づいてくる足音が聞こえるよ。",
        "modes": ["reference"],
    },
    {
        "id": "ja_whisper_2",
        "name": "日语低语 2",
        "lang": "ja",
        "style": "囁き声",
        "text": "内緒だけど、この秘密の扉を開ける暗号は、もう分かってるんだ。",
        "modes": ["reference"],
    },
    {
        "id": "en_calm_1",
        "name": "英语平静 1",
        "lang": "en",
        "style": None,
        "text": "The quiet afternoon sunlight streams through the tall trees along the avenue.",
        "modes": ["reference"],
    },
    {
        "id": "en_calm_2",
        "name": "英语平静 2",
        "lang": "en",
        "style": None,
        "text": "Reading an inspiring book with a warm cup of tea brings genuine peace of mind.",
        "modes": ["reference"],
    },
]


def generate_listen_pack(
    voice_asset: VoiceAsset,
    packs_dir: str = "packs",
    registry_dir: str = "registry",
    cli_path: Optional[str] = None,
    base_model_path: Optional[str] = None,
    acoustic_model_path: Optional[str] = None,
) -> str:
    """为指定 VoiceAsset 生成负责人手动试听包"""
    from vf_service.config import (
        get_voxcpm2_acoustic_model_path,
        get_voxcpm2_base_model_path,
        get_voxcpm2_cli_path,
    )

    cli_path = cli_path or get_voxcpm2_cli_path() or "voxcpm2-cli.exe"
    base_model_path = base_model_path or get_voxcpm2_base_model_path() or "VoxCPM2-BaseLM-Q8_0.gguf"
    acoustic_model_path = acoustic_model_path or get_voxcpm2_acoustic_model_path() or "VoxCPM2-Acoustic-F16.gguf"
    safe_vid = voice_asset.voice_id.replace("/", "_").replace("\\", "_")
    pack_dir = os.path.abspath(os.path.join(packs_dir, safe_vid))
    os.makedirs(pack_dir, exist_ok=True)

    # 1. 复制参考音频与文本
    vox_ref = voice_asset.backend_profiles.voxcpm2
    ref_filename = vox_ref.reference_audio if (vox_ref and vox_ref.reference_audio) else "master.wav"
    v_base = os.path.join(registry_dir, "voices", safe_vid, f"v{voice_asset.version}")
    src_ref_path = os.path.join(v_base, ref_filename)

    # 兼容查找
    if not os.path.exists(src_ref_path) and os.path.exists(v_base):
        for cand in os.listdir(v_base):
            if "ref16k" in cand or cand == "master.wav":
                src_ref_path = os.path.join(v_base, cand)
                break

    # 确定复制目标名与批处理中的参考音频名
    is_16k = ("ref16k" in os.path.basename(src_ref_path)) if os.path.exists(src_ref_path) else False
    target_ref_basename = "master_ref_16k.wav" if is_16k else "master.wav"
    dst_ref_path = os.path.join(pack_dir, target_ref_basename)

    if os.path.exists(src_ref_path):
        if os.path.exists(dst_ref_path):
            try:
                os.chmod(dst_ref_path, 0o666)
                os.remove(dst_ref_path)
            except Exception:
                pass
        shutil.copyfile(src_ref_path, dst_ref_path)
        try:
            os.chmod(dst_ref_path, 0o666)
        except Exception:
            pass

    master_text = voice_asset.master.text
    with open(os.path.join(pack_dir, "master_text.txt"), "w", encoding="utf-8") as f:
        f.write(master_text.strip())

    # 2. 转换 Windows 绝对路径（未配置 VoxCPM2 CLI 时使用通用占位名）
    win_cli = cli_path if os.path.basename(cli_path) == cli_path else wsl_to_win_path(cli_path)
    win_base = base_model_path if os.path.basename(base_model_path) == base_model_path else wsl_to_win_path(base_model_path)
    win_acoust = acoustic_model_path if os.path.basename(acoustic_model_path) == acoustic_model_path else wsl_to_win_path(acoustic_model_path)
    win_pack = wsl_to_win_path(pack_dir)
    win_ref_audio = f"{win_pack}\\{target_ref_basename}"

    # 获取用于 VoxCPM2 prompt 的文本 (优先使用专属定制的 prompt_text，如 P5 的探针切片)
    vox_prompt_text = master_text
    if voice_asset.backend_profiles and voice_asset.backend_profiles.voxcpm2:
        if voice_asset.backend_profiles.voxcpm2.prompt_text:
            vox_prompt_text = voice_asset.backend_profiles.voxcpm2.prompt_text

    # 3. 构造 run_reference.bat (标准克隆与情绪场景)
    ref_bat_lines = [
        "@echo off",
        "chcp 65001 >nul",
        'cd /d "%~dp0"',
        "echo ==================================================",
        f"echo  VisuForge VoiceFusion - 手动渲染测试 (Reference 模式)",
        f"echo  Voice ID: {voice_asset.voice_id}",
        "echo ==================================================",
        'if not exist "manual_renders" mkdir "manual_renders"',
        "",
    ]

    for sc in STANDARD_SCENARIOS:
        if "reference" not in sc["modes"]:
            continue
        sc_id = sc["id"]
        cfg_val = 2.0 if sc["lang"] == "en" else 2.5
        t_str = f"（{sc['style']}）{sc['text']}" if sc["style"] else sc["text"]
        out_wav = f"manual_renders\\ref_{sc_id}.wav"
        cmd = f'"{win_cli}" -t "{t_str}" -r "{win_ref_audio}" -o "{win_pack}\\{out_wav}" --cfg {cfg_val} --seed 42 "{win_base}" "{win_acoust}"'
        ref_bat_lines.append(f"echo [渲染场景: {sc['name']}]...")
        ref_bat_lines.append(cmd)
        ref_bat_lines.append("")

    ref_bat_lines.append("echo 渲染完成！音频已输出至 manual_renders 文件夹。")
    ref_bat_lines.append("pause")

    with open(os.path.join(pack_dir, "run_reference.bat"), "w", encoding="utf-8-sig", newline="") as f:
        f.write("\r\n".join(ref_bat_lines) + "\r\n")

    # 4. 构造 run_ultimate.bat (极致克隆模式，仅同语种平静场景，禁止跨语种续写)
    ult_bat_lines = [
        "@echo off",
        "chcp 65001 >nul",
        'cd /d "%~dp0"',
        "echo ==================================================",
        f"echo  VisuForge VoiceFusion - 手动渲染测试 (Ultimate 模式)",
        f"echo  Voice ID: {voice_asset.voice_id}",
        "echo ==================================================",
        'if not exist "manual_renders" mkdir "manual_renders"',
        "",
    ]

    for sc in STANDARD_SCENARIOS:
        if "ultimate" not in sc["modes"]:
            continue
        sc_id = sc["id"]
        cfg_val = 2.0 if sc["lang"] == "en" else 2.5
        out_wav = f"manual_renders\\ult_{sc_id}.wav"
        cmd = f'"{win_cli}" -t "{sc["text"]}" --prompt-wav "{win_ref_audio}" --prompt-text "{vox_prompt_text}" -o "{win_pack}\\{out_wav}" --cfg {cfg_val} --seed 42 "{win_base}" "{win_acoust}"'
        ult_bat_lines.append(f"echo [渲染平静场景: {sc['name']}]...")
        ult_bat_lines.append(cmd)
        ult_bat_lines.append("")

    ult_bat_lines.append("echo 渲染完成！音频已输出至 manual_renders 文件夹。")
    ult_bat_lines.append("pause")

    with open(os.path.join(pack_dir, "run_ultimate.bat"), "w", encoding="utf-8-sig", newline="") as f:
        f.write("\r\n".join(ult_bat_lines) + "\r\n")

    # 5. 构造 listening_sheet.csv
    csv_path = os.path.join(pack_dir, "listening_sheet.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Voice ID", "模式", "场景编号", "场景名称", "合成文本", "渲染音频文件",
            "是否同一人(Y/N)", "是否有两人叠加感(Y/N)", "有无杂音/蜂鸣(无/轻微/明显)", "自然度评分(1-5)", "备注"
        ])
        for sc in STANDARD_SCENARIOS:
            for m in sc["modes"]:
                prefix = "ref" if m == "reference" else "ult"
                writer.writerow([
                    voice_asset.voice_id,
                    m,
                    sc["id"],
                    sc["name"],
                    sc["text"],
                    f"manual_renders/{prefix}_{sc['id']}.wav",
                    "", "", "", "", ""
                ])

    return pack_dir
