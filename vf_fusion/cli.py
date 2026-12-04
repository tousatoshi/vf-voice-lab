"""
vf_fusion/cli.py - vf-fuse 命令行接口
用法: vf-fuse --a A.wav --b B.wav --alpha 0.4 --config C3 --boost 1.15 --lang ja --out out/
"""

import argparse
import os
import sys
import torch
import soundfile as sf

from .fuse import fuse_pair
from .master_text import PROBE_TEXTS, FULL_MASTER_TEXTS
from .speaker_space import load_mu
from .preprocess import extract_windowed_embedding
from .qwen_engine import QwenFusionEngine


def main():
    parser = argparse.ArgumentParser(description="VisuForge VoiceFusion CLI")
    parser.add_argument("--a", required=True, help="声源 A 音频文件路径")
    parser.add_argument("--b", required=True, help="声源 B 音频文件路径")
    parser.add_argument("--alpha", type=float, default=0.5, help="声源 B 的融合占比 [0.0, 1.0]")
    parser.add_argument("--config", default="C2", choices=["C1", "C2", "C3", "C4"], help="融合配置")
    parser.add_argument("--boost", type=float, default=1.0, help="残差模长增强系数 residual_boost (C3/C4)")
    parser.add_argument("--mu", default="pool", choices=["pool", "jvs", "none"], help="均值空间")
    parser.add_argument("--lang", default="ja", choices=["ja", "zh", "en"], help="母版语言")
    parser.add_argument("--text", default=None, help="自定义生成文本 (留空则使用标准探针母版文本)")
    parser.add_argument("--segmented", action="store_true", help="是否采用按句生成+250ms静音拼接")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--out", default="out/", help="输出目录")

    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print(f"=== vf-fuse 启动 ===")
    print(f"声源 A: {args.a}")
    print(f"声源 B: {args.b}")
    print(f"占比 alpha: {args.alpha}, 配置: {args.config}, boost: {args.boost}, 语言: {args.lang}")

    # 1. 启动引擎
    engine = QwenFusionEngine()

    # 2. 提取 A/B 窗口均值 embedding
    print("提取声源 A 窗口 embedding...")
    emb_a, stats_a = extract_windowed_embedding(args.a, tts_model=engine.tts)
    print("提取声源 B 窗口 embedding...")
    emb_b, stats_b = extract_windowed_embedding(args.b, tts_model=engine.tts)

    # 3. 加载 mu (若配置需要)
    mu_tensor = None
    if args.config in ["C3", "C4"] or args.mu != "none":
        pool_dict = {"A": emb_a, "B": emb_b} if args.mu == "pool" else None
        mu_tensor, mu_desc = load_mu(mu_type=args.mu, pool_embs=pool_dict)
        print(f"使用均值空间: {mu_desc}")

    # 4. 融合
    fused_emb = fuse_pair(
        emb_a,
        emb_b,
        alpha=args.alpha,
        config=args.config,
        mu=mu_tensor,
        residual_boost=args.boost,
    )
    print(f"向量融合完成: shape={fused_emb.shape}, norm={torch.norm(fused_emb).item():.2f}")

    # 5. 推理生成音频
    target_text = args.text or PROBE_TEXTS[args.lang]
    print(f"生成文本: {target_text}")
    if args.segmented:
        wav, sr, segments, meta = engine.generate_segmented(
            text=target_text,
            spk_embedding=fused_emb,
            lang=args.lang,
            seed=args.seed,
        )
    else:
        wav, sr, meta = engine.generate(
            text=target_text,
            spk_embedding=fused_emb,
            lang=args.lang,
            seed=args.seed,
        )

    # 6. 保存音频
    out_wav_path = os.path.join(
        args.out,
        f"fused_{args.config}_boost{args.boost}_a{args.alpha}_{args.lang}_seed{args.seed}.wav"
    )
    sf.write(out_wav_path, wav, sr)
    print(f"母版音频已生成: {out_wav_path} (时长: {meta['actual_dur_s']:.2f}s, RTF: {meta['rtf']:.2f})")


if __name__ == "__main__":
    main()
