<h1 align="center">🧬 VisuForge Voice Fusion Lab (<code>vf-voice-lab</code>)</h1>

<p align="center">
  <b>Zero-Shot Multi-Speaker Voice Fusion & Controllable Voice Asset Platform</b><br>
  <b>面向 AI 原生 ACGN 互动内容、视觉小说与音声剧的「零样本多音色融合与可控声音资产管理平台」</b>
</p>
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue.svg" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.5%2B%20(CUDA%2012.x)-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/Fusion%20Kernel-Qwen3--TTS--12Hz--1.7B--Base-6f42c1.svg" alt="Qwen3-TTS">
  <img src="https://img.shields.io/badge/Render%20Backends-VoxCPM2%2048kHz%20%7C%20Fish%20S2%20Pro%20%7C%20Qwen3--TTS-009688.svg" alt="Backends">
  <img src="https://img.shields.io/badge/Workbench-Gradio%20%2B%20FastAPI-orange.svg" alt="Gradio FastAPI">
  <img src="https://img.shields.io/badge/License-Apache%202.0-lightgrey.svg" alt="License">
</p>

---

## 📑 目录 (Contents)

- [1. 项目背景与核心架构哲学](#1-项目背景与核心架构哲学)
- [2. 核心技术特性 (Highlights)](#2-核心技术特性-highlights)
- [3. 系统架构与双阶段工作流](#3-系统架构与双阶段工作流)
- [4. 核心算法规格与数学原理](#4-核心算法规格与数学原理)
  - [4.1 说话人空间统计与去均值残差恢复 (C1–C4 算子)](#41-说话人空间统计与去均值残差恢复-c1c4-算子)
  - [4.2 独立双验证器闭环等渗校准 (Closed-Loop Isotonic Calibration)](#42-独立双验证器闭环等渗校准-closed-loop-isotonic-calibration)
  - [4.3 正交声学属性轴潜空间微调 (Latent Attribute Steering)](#43-正交声学属性轴潜空间微调-latent-attribute-steering)
  - [4.4 自举 ICL 母版提质 (M0 → M1) 与分句护栏](#44-自举-icl-母版提质--m_0-to-m_1--与分句护栏)
- [5. 快速开始与环境部署 (Quick Start)](#5-快速开始与环境部署-quick-start)
  - [5.1 硬件配置与跨环境架构 (WSL2 + Windows Interop)](#51-硬件配置与跨环境架构-wsl2--windows-interop)
  - [5.2 方式一：启动 Gradio 全功能声线融合工作台](#52-方式一启动-gradio-全功能声线融合工作台)
  - [5.3 方式二：调用 FastAPI RESTful 服务接口](#53-方式二调用-fastapi-restful-服务接口)
  - [5.4 方式三：使用 CLI 命令行工具](#54-方式三使用-cli-命令行工具)
- [6. 实验基准与客观评测结果 (Evaluation Benchmarks)](#6-实验基准与客观评测结果-evaluation-benchmarks)
  - [6.1 去均值空间统计与中点残差收缩率实测](#61-去均值空间统计与中点残差收缩率实测)
  - [6.2 残差缩放敏感性实验 (s ∈ [0.5, 1.5])](#62-残差缩放敏感性实验--s-in-05-15-)
  - [6.3 C1 ~ C4 融合算子全量评测排行榜 (Stage A, N=96)](#63-c1--c4-融合算子全量评测排行榜-stage-a-n96)
  - [6.4 四维声学属性轴单调性验证与闭环校准](#64-四维声学属性轴单调性验证与闭环校准)
  - [6.5 下游克隆参数终审：母版语种对照与 CFG 扫描](#65-下游克隆参数终审母版语种对照与-cfg-扫描)
- [7. 已知物理局限与后续演进路线 (Limitations & Roadmap)](#7-已知物理局限与后续演进路线-limitations--roadmap)
  - [7.1 跨模型非对称采样率鸿沟与高频损耗分析](#71-跨模型非对称采样率鸿沟与高频损耗分析)
  - [7.2 融合母版的情绪张力收敛现象与工程使用建议](#72-融合母版的情绪张力收敛现象与工程使用建议)
- [8. 开源许可与致谢 (License & Acknowledgments)](#8-开源许可与致谢-license--acknowledgments)

---

## 1. 项目背景与核心架构哲学

**VisuForge Voice Fusion Lab (`vf-voice-lab`)** 是面向 **VisuForge（AI角色陪伴与多模态互动创作平台）** 研发的零样本多音色融合与声音资产管理平台。在视觉小说、音声剧与多智能体角色伴侣场景中，单一的「零样本语音克隆」受限于现有声源样本，而「文本音色设计（Voice Design）」则存在跨次抽卡随机性大、难以精确控制混合特征的痛点。

本项目旨在不依赖微调训练的前提下，将 **2 个或 3 个不同音色的语音按可控占比与声学属性融合为一个全新的、稳定的角色声线**。为此，系统确立了三大核心设计铁律：

1. **创建与消费解耦（融合只在创建 Voice Asset 时发生一次）**：
   在资产创建期，利用 `Qwen3-TTS-12Hz-1.7B-Base` 显式暴露的 2048 维说话人嵌入空间（`VoiceClonePromptItem.ref_spk_embedding`）执行代数融合、校准与自举提质，产出一段带标准已知转写文本的**融合母版音频（`master.wav`，原生 24kHz）**并固化为不可变的 `voice_id`。在高频日常合成期，下游推理后端（`Fish Audio S2 Pro`、`VoxCPM2`、`Qwen3-TTS`）均直接将该母版当作普通零样本克隆参考音频消费，日常推理完全不触碰融合内核。
2. **占比是实测量而非声明量（White-Box Calibrated Share）**：
   说话人向量空间的线性权重 $\alpha$ 与听感/验证器空间的实际偏向并非线性关系。系统引入与生成模型完全独立的双说话人验证器（`ECAPA-VoxCeleb` 主 + `WavLM-SV` 辅），通过单调等渗回归（`IsotonicRegression`）建立声源对专属校准曲线，使滑杆占比直接对应真实声学位置。
3. **资产不可变与白盒可审计（Immutable Registry & Audit Trail）**：
   每个注册入库的 `voice_id@v1` 均由 `master.wav` 的 `SHA-256` 内容哈希唯一锁定，拒绝任何覆盖篡改；所有声源导入、母版提交、模型渲染与导出操作均实时写入结构化审计日志 `registry/audit.jsonl`。

---

## 2. 核心技术特性 (Highlights)

- 🧬 **零上游侵入的向量注入与 C1–C4 融合算子族**：无需修改 `Qwen3-TTS` 一行上游源码，直接通过构造 `VoiceClonePromptItem` 注入 2048 维融合张量（注入等价性余弦相似度 `1.000000`）。针对原始空间中全局公共分量占比超 95% 导致的「中点残差萎缩 32.09%」现象，设计了基于全局池均值 $\mu_{\text{pool}}$ 的 **`C3`（去均值 + Lerp + 残差模长恢复 + `residual_boost`）** 与 **`C2`（Raw + Slerp + 算术模长恢复）** 智能路由机制。
- 📐 **去均值验证器空间与闭环等渗校准**：在 `SpeechBrain ECAPA-VoxCeleb` 与 `Microsoft WavLM-Base-Plus-SV` 双验证器空间内执行全局去均值（ $\mu_v$ ）与端点跨度归一化 $\tilde{t} = (\hat{t} - \hat{t}_0)/(\hat{t}_1 - \hat{t}_0)$ ，使 8 组基准声源对可控率达 **100%**，未见目标位置闭环反查平均绝对误差 **MAE = 0.0653**（远优于 $\le 0.10$ 门槛），并支持 $N=3$ 三声源乘性权重更新校准。
- 🎛️ **四维正交声学属性轴潜空间微调（Latent Attribute Steering）**：基于公开多说话人语料（JVS + S0 声源池）与 `Parselmouth (Praat)` 提取物理声学特征，通过岭回归拟合出 **`pitch`（音高）**、**`brightness`（明亮度）**、**`breathiness`（气声度）**、**`formant`（共振峰体型）** 4 条潜空间编辑轴，在 $\beta \in [-2\sigma, +2\sigma]$ 扫描下实测物理声学量单调性 **Spearman $|\rho|$ 全部达到 `1.0000`**。
- 🔄 **自举 ICL 母版提质（ $M_0 \to M_1$ ）与分句 EOS 护栏**：针对 `x_vector_only_mode` 初代母版（ $M_0$ ）细节偏弱的问题，将 $M_0$ 与已知标准文本重新编码为 12Hz 码本前缀 `ref_code`，同时将 `ref_spk_embedding` 覆写为融合向量 $e_{\text{fused}}$ 生成自举 ICL 母版（ $M_1$ ），结合按标点分句 + 250ms 静音拼接与分语种动态 `max_new_tokens` 护栏，跨句内部一致性 $M_3$ 提升至 **0.8488 ~ 0.9114**，全流程数千次生成 **0 EOS 跑飞**。
- 🖥️ **8GB 显存单卡智能调度与全功能 Gradio 融合工作台**：内置 `gpu_lock` 与 `ModelScheduler` 动态卸载机制，在单张 **8GB 显存消费级 NVIDIA GPU** 上无缝切换 PyTorch（Qwen3-TTS / 双验证器）、轻量化 `Faster-Whisper` 与可选的本地 `voxcpm2-cli.exe`（GGUF）后端，提供集「多源融合、实时客观评分、在线试合成、不可变资产管理、Fish Audio S2 Pro 语音包一键导出」于一体的 4-Tab Web 工作台。

---

## 3. 系统架构与双阶段工作流

```text
┌──────────────────────── 阶段一：创建 Voice Asset（低频，一次性融合） ────────────────────────┐
│                                                                                              │
│  声源输入 A.wav, B.wav, (C.wav)  [内置 14 条 S0 设计声源池 / 用户上传自定义 WAV/MP3]          │
│     │  ① 预处理与质检 (preprocess.py)：单声道化 / SNR 信噪比与削波拦截 / 3s 滑窗均值提取      │
│     ▼                                                                                        │
│  Qwen3-TTS Speaker Encoder (ECAPA-TDNN, 2048-dim) + 独立双验证器特征缓存                     │
│     │  ② 核心融合 (fuse.py & speaker_space.py)：                                             │
│     │     Auto 智能路由 (近音高 C3: μ_pool 去均值+Lerp+残差恢复×s / 远音高 C2: Raw+Slerp)    │
│     │     + 四维声学属性轴偏移 (pitch / brightness / breathiness / formant)                  │
│     ▼                                                                                        │
│  Qwen3-TTS-12Hz-1.7B-Base (x_vector_only_mode) ──► 分句生成 (250ms 静音拼接) ──► 初版候选 M0 │
│     │  ③ 自举 ICL 提质 (generate_bootstrapped_icl)：                                         │
│     │     以 M0 + 已知文本提取 12Hz ref_code，覆写 ref_spk_embedding = e_fused ──► 提质版 M1 │
│     │  ④ 六维客观质检 (score.py)：实测占比 t_tilde / MAE / 跨句 M3 / 假名 CER / MOS / 防复制 │
│     ▼                                                                                        │
│  确认提交 (Commit) ──► 不可变声音资产库 (registry/voices/<voice_id>/v1/)                     │
│     ├── master.wav (24kHz 原生无损母版，SHA-256 锁定) + master_text.txt                      │
│     ├── vf_<id8>_ref16k.wav (可选 16kHz 滤波参考副本) + fusion_config.json                   │
│     └── 自动拟合并落盘声源对校准曲线 (calibrations/cal_<voice_id>_<A>_<B>.json)              │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
                                               │
                                               ▼ 唯一不可变标识: voice_id
┌──────────────────────── 阶段二：消费 Voice Asset（高频，零样本克隆渲染） ────────────────────┐
│                                                                                              │
│  TTS(voice_id, text, lang) ─┬─► Fish Audio S2 Pro (旗舰后端：导出语音包，强情绪标签控制)│
│                             ├─► VoxCPM2 CLI GGUF (本地 48kHz 后端：reference 标准克隆模式)   │
│                             └─► Qwen3-TTS ICL (本地 24kHz 快速对照后端：复用母版 ICL Prompt) │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
```

## 4. 核心算法规格与数学原理

### 4.1 说话人空间统计与去均值残差恢复 (C1–C4 算子)

通过对 `Qwen3-TTS-12Hz-1.7B-Base` 的 `Qwen3TTSSpeakerEncoder` 源码（`modeling_qwen3_tts.py`）核验与实测发现：其最后一层为无 L2 归一化的线性层（`Conv1d`），输出的 2048 维向量模长高度收敛于 **17.00 ~ 17.36**（变异系数 $\text{CV} = 1.21\%$ ）。然而，任意两个不同说话人向量的原始（Raw）余弦相似度高达 **0.9418 ~ 0.9697**——这是因为模长 $17.36$ 中有约 **16.90**（占比 $\gt 95\%$ ）是全体说话人共享的全局公共均值分量 $\mu_{\text{pool}}$ ，而真正表征说话人独特身份的特异性残差 $r_i = e_i - \mu_{\text{pool}}$ 平均模长仅为 **3.99**。

若直接在 Raw 空间对同性别近音高声源做插值，中点残差模长会自然萎缩 **32.09%**（从 $3.99$ 跌至 $2.71$ ），导致合成音色向平庸的“公共平均人”退化。为此，`vf_fusion/fuse.py` 实现了四种命名配置：

| **配置编号**    | **运算空间**                   | **方向插值算子**     | **模长 / 残差恢复策略**                                      | **适用声源配对场景**                                         |
| --------------- | ------------------------------ | -------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **C1**          | Raw 原始空间                   | `lerp` 线性插值      | 不恢复模长（对照基线）                                       | 仅作学术消融对照（存在中点残差稀释）                         |
| **C2**          | Raw 原始空间                   | `slerp` 球面线性插值 | 算术均值恢复总模长： $n_F = (1-\alpha)\Vert e_A\Vert + \alpha\Vert e_B\Vert$ | **同性别远音高**（ $\Delta F_0 \gt 80\text{ Hz}$ ）/ **跨性别 / 跨语言** |
| **C3** *(默认)* | $\mu_{\text{pool}}$ 去均值空间 | `lerp` 线性插值      | **恢复残差模长并施加增益** $s$ ： $r_F = \hat{r}_{\text{interp}} \cdot [(1-\alpha)\Vert r_A\Vert + \alpha\Vert r_B\Vert] \cdot s$ | **同性别近音高**（ $\Delta F_0 \le 80\text{ Hz}$ ）**强烈推荐**（默认 $s = 1.15$ ） |
| **C4**          | $\mu_{\text{pool}}$ 去均值空间 | `slerp` 球面线性插值 | 恢复残差模长并施加增益 $s$                                   | 去均值球面插值备选方案                                       |

> **关键实现约束**：`C3 / C4` 中的 $\mu$ 必须使用由 `speaker_space.load_mu()` 加载的**全局说话人池均值** $\mu_{\text{pool}}$ （保存于 `test_data/s0_pool_embs.pt`），严禁使用两声源自身的中点 $0.5(e_A + e_B)$ （否则在 $\alpha=0.5$ 时残差将发生 $180^\circ$ 相消归零）。

### 4.2 独立双验证器闭环等渗校准 (Closed-Loop Isotonic Calibration)

为避免“用 Qwen 编码器评估 Qwen 生成结果”的自证偏差，`vf_fusion/verifiers.py` 封装了两个独立的第三方说话人验证模型：**`speechbrain/spkrec-ecapa-voxceleb`（主验证器，192 维，跨话语 AUC = 0.9987）** 与 **`microsoft/wavlm-base-plus-sv`（辅验证器，512 维）**。

1. **验证器空间去均值**：提取验证器特征后，先减去预计算的验证器全局均值向量 $\mu_v$ （`eval/validator_means.pt`），计算融合母版 $y$ 与源 $A, B$ 的去均值余弦相似度 $c_A, c_B$ 及原始位置：

   $$\hat{t}(y) = \frac{\max(c_B, \epsilon)}{\max(c_A, \epsilon) + \max(c_B, \epsilon)} \in [0, 1]$$

2. **端点跨度归一化**：鉴于纯声源重渲染存在固有天花板，以纯源端点 $\hat{t}_0 = \hat{t}(\alpha=0)$ 与 $\hat{t}_1 = \hat{t}(\alpha=1)$ 进行归一化（跨度 $\Delta t = \hat{t}_1 - \hat{t}_0 \ge 0.15$ 判定为可控）：

   $$\tilde{t}(y) = \text{clip}\left(\frac{\hat{t}(y) - \hat{t}_0}{\hat{t}_1 - \hat{t}_0},\ 0.0,\ 1.0\right)$$

3. **等渗回归与反查**：通过 `IsotonicRegression` 拟合单调映射 $\alpha \mapsto \tilde{t}$ 并持久化至 `calibrations/cal_*.json`，用户给定目标占比 $t_{\text{req}}$ 时直接反查最优插值权重 $\alpha^*$ 。

### 4.3 正交声学属性轴潜空间微调 (Latent Attribute Steering)

在 44 位独立说话人样本（JVS 30 人 + S0 声源池 14 人）上提取 2048 维 Qwen 嵌入矩阵 $X \in \mathbb{R}^{N \times 2048}$ 与客观声学属性向量 $y$ ，通过岭回归（`Ridge`）求解单位方向向量 $d_{\text{attr}}$ （固化于 `calibrations/attribute_axes.pt`）：

$$e_{\text{steered}} = \text{NormMatch}\left(e_{\text{fused}} + \beta \cdot \sigma_{\text{proj}} \cdot d_{\text{attr}},\ \|e_{\text{fused}}\|\right), \quad \beta \in [-2.0, +2.0]$$

支持在不触碰外部物理变声器的情况下，直接在 Qwen 潜空间连续调节 **音高 (`pitch`)**、**明亮度 (`brightness`)**、**气声度 (`breathiness`)** 与 **共振峰体型 (`formant`)**。

### 4.4 自举 ICL 母版提质 ($M_0 \to M_1$) 与分句护栏

1. **分句生成与 250ms 静音拼接**：长母版文本按标点切分为独立子句生成，句间插入 250ms 静音，彻底消除长句尾音色漂移。
2. **分语言语速校准与 EOS 护栏**：根据实测语速设定预期时长（日语 $0.5 + 0.18 \times \text{chars}$ ，中文 $0.5 + 0.22 \times \text{chars}$ ，英语 $0.5 + 0.45 \times \text{words}$ ），设置 `max_new_tokens = int(expected_dur * 1.8 * 12)`。
3. **自举 ICL（Bootstrapped ICL）**：将初版候选 $M_0$ 及其已知文本传入 `create_voice_clone_prompt(..., x_vector_only_mode=False)` 构建 12Hz 声学上下文 `ref_code`，随后将 `item.ref_spk_embedding` 强制覆写为融合向量 $e_{\text{fused}}$ 生成 $M_1$ ，显著提升咬字自然度与跨句稳定性。

## 5. 快速开始与环境部署 (Quick Start)

### 5.1 硬件配置与跨环境架构 (WSL2 + Windows Interop)

本项目针对 **WSL2 (Ubuntu) + Windows 11** 与 **原生 Linux** 进行了深度优化，在单张 **8GB 显存消费级 NVIDIA 显卡** 上即可完整运行：

- **WSL2 / Linux 侧（Python 3.10+ 虚拟环境，推荐 3.12）**：运行 `FastAPI`、`Gradio`、`Qwen3-TTS-12Hz-1.7B-Base`（静态显存约 4.0GB，峰值 4.75GB）、`DualVerifier` 及 `Faster-Whisper`（显存充足时使用 `CUDA int8_float16` 极速评测，不足时自动回退 CPU `int8`）。模型权重默认存储于 WSL2 原生 `ext4` 目录（`$HOME/.cache/vf-voice-lab/models`）以获得极速冷加载。
- **可选扩展后端（Windows 原生 C++ GGUF 引擎）**：如需使用 `VoxCPM2` 48kHz 推理，可在 `.env` 中配置 `VOXCPM2_CLI_PATH`、`VOXCPM2_BASE_MODEL_PATH` 与 `VOXCPM2_ACOUSTIC_MODEL_PATH`；未安装或未配置时，工作台将自动优雅降级为内置 **`Qwen3-TTS ICL (24kHz 输出)`** 后端，开箱即用无需额外配置。

### 5.2 方式一：一键全自动部署并启动 Gradio 工作台（推荐）

#### Windows (WSL2) 一键双击启动
克隆仓库后，在 Windows 资源管理器中直接双击根目录下的 **`start_workbench.bat`**（或在终端执行 `./setup_and_run.sh`）。脚本将全自动依次完成：
1. 动态转换当前仓库路径至 WSL2，并在 WSL2 原生 `ext4`（`$HOME/.venvs/vf-voice-lab`）创建独立虚拟环境；
2. 自动检测 NVIDIA GPU 与 CUDA 环境，安装匹配的 `torch` / `torchaudio` 与 `requirements.txt`（二次启动自动跳过）；
3. 自动从 `.env.example` 生成 `.env`，并调用 `scripts/download_models.py` 断点续传下载全部 4 个核心模型（自动探测 `huggingface.co` 连通性，超时时自动切换至 `hf-mirror.com` 镜像）；
4. 启动 `FastAPI + Gradio` 服务，待服务就绪后自动在浏览器打开 **`http://127.0.0.1:7860`**。

#### Linux / WSL2 终端一键启动与测试
```bash
# 1. 赋予脚本可执行权限并一键部署启动
chmod +x setup_and_run.sh
./setup_and_run.sh

# 2. 若仅需完成环境与模型准备（不启动 Web 服务）
./setup_and_run.sh --setup-only

# 3. 运行全量自动化单元测试套件 (含自动 teardown 零残留保障)
~/.venvs/vf-voice-lab/bin/pytest tests/ -v
```

启动后工作台提供 4 大核心功能区：

- **🧬 Tab 1 — 声线融合与母版工作台 (Voice Fusion Studio)**：支持 2~3 声源自由配比（内置 14 条 S0 声源或本地上传 WAV/MP3 自动质检入库）、等渗校准开关、`Auto/C1/C2/C3/C4` 算子选择、残差强化系数 `s`（`0.80~1.35`）、4 大声学属性轴滑杆、可选 Praat DSP 兜底、`M0` 与 `M1 (ICL)` 双轨音频与六维真实评分对比、自定义 `voice_id` 不可变入库（默认保持 24kHz 原生无损母版，可选生成 16kHz 副本），并在顶部标题栏提供 **`🛑 停止服务并释放显存`** 一键安全停机按钮。
- **🎙️ Tab 2 — 零样本克隆试合成剧场 (Live TTS Playground)**：动态加载已注册 `voice_id`，支持切换 **24kHz 原生母版（推荐，通透无损）** 或 **16kHz 参考副本**，支持切换 `VoxCPM2 CLI (48kHz 输出)` 与 `Qwen3-TTS ICL (24kHz 输出)`（未检测到 VoxCPM2 时自动默认选择 `Qwen3-TTS ICL`），内置日文短文本、日文长文本、中文文本、英文文本一键预设，并实时回显底层执行的完整 CLI 指令。
- **📦 Tab 3 — 资产库管理与导出中心 (Voice Registry & Export)**：实时浏览不可变资产清单，支持一键生成 **Fish Audio S2 Pro 语音库注册包**（输出至 `packs/fish_<voice_id>/`，含 24kHz `master.wav`、`master_text.txt` 与注册说明）及更新 VoxCPM2 本地批处理试听包（`packs/<voice_id>/`）。
- **📈 Tab 4 — 校准曲线与系统审计白盒视图 (Calibration & Audit Logs)**：实时查看与刷新 `calibrations/cal_*.json` 等渗回归曲线网格数据及 `registry/audit.jsonl` 操作审计流水。

### 5.3 方式二：调用 FastAPI RESTful 服务接口

服务启动后可访问交互式 OpenAPI 文档 **`http://127.0.0.1:7860/docs`**，核心端点包括：

| **HTTP 方法与路由**                        | **功能说明**                                                 |
| ------------------------------------------ | ------------------------------------------------------------ |
| `GET  /v1/sources`                         | 列出内置 14 条 S0 声源与所有已上传的自定义声源元数据         |
| `POST /v1/sources`                         | 上传新 WAV/MP3 声源，自动执行 SNR/削波/F0 质检并缓存 2048 维 Qwen Embedding |
| `POST /v1/fusions/preview`                 | 执行多声源向量融合、属性轴微调，生成 $K$ 组 `M0` 与 `M1` 候选母版并返回真实六维客观指标 |
| `POST /v1/fusions/commit`                  | 将选定候选母版正式提交为不可变 `VoiceAsset`（锁定 SHA-256，自动拟合并保存校准文件） |
| `GET  /v1/voices` & `/v1/voices/{id}`      | 查询已注册 Voice 资产清单、母版路径及 `fusion_config.json` 配方详情 |
| `POST /v1/voices/{id}/export_pack`         | 一键导出 `Fish Audio S2 Pro` 注册包与 `VoxCPM2` 本地试听包（返回 Windows 绝对路径） |
| `POST /v1/tts`                             | 使用已注册 `voice_id` 调用 `voxcpm2`（48kHz）或 `qwen`（24kHz）执行在线零样本克隆合成 |
| `GET  /v1/calibrations` & `/v1/audit_logs` | 白盒读取所有校准曲线 JSON 与最新系统审计日志                 |
| `POST /v1/system/shutdown`                 | 安全卸载全部模型并释放显存，写入审计日志后优雅退出服务进程   |

### 5.4 方式三：使用 CLI 命令行工具

```bash
# 直接通过命令行融合两个声源音频并输出母版
python -m vf_fusion.cli --a vf_sources/s0/F1_s0.wav --b vf_sources/s0/F4_s0.wav --alpha 0.5 --config C2 --out masters/cli_out/
```

## 6. 实验基准与客观评测结果 (Evaluation Benchmarks)

以下全部数据均直接溯源自本项目多阶段真实落盘的实验基准报告（`eval/*.json`）。

### 6.1 去均值空间统计与中点残差收缩率实测

> 数据来源：`eval/p1_space_and_residual_report.json`（14 条冻结 S0 声源，2048 维 Qwen 嵌入空间）

| **均值空间 (μ)**                       | **Raw 模长均值** | **残差模长均值 ∥e−μ∥** | **Raw 两两余弦均值 (Min ~ Max)** | **去均值残差两两余弦均值 (Min ~ Max)** | **两源中点 lerp(0.5) 残差收缩率**   |
| -------------------------------------- | ---------------- | ---------------------- | -------------------------------- | -------------------------------------- | ----------------------------------- |
| **`none` (不中心化)**                  | 17.36            | 17.36                  | **0.9418** (0.8982 ~ 0.9848)     | 0.9418 (0.8982 ~ 0.9848)               | 1.47% *(假象，被公共分量掩盖)*      |
| $\mu_{\text{JVS}}$ **(JVS 30人)**      | 17.36            | 5.21                   | 0.9418 (0.8982 ~ 0.9848)         | **0.3568** (-0.0435 ~ 0.8553)          | **17.88%**                          |
| $\mu_{\text{pool}}$ **(14条设计声源)** | 17.36            | **3.99**               | 0.9418 (0.8982 ~ 0.9848)         | **-0.0698** (-0.5314 ~ 0.6806)         | **32.09%** *(真实特异性萎缩近 1/3)* |

### 6.2 残差缩放敏感性实验 ($s \in [0.5, 1.5]$)

> 数据来源：`eval/p1_space_and_residual_report.json`（验证公式 $e = \mu_{\text{pool}} + s \cdot (e - \mu_{\text{pool}})$ 对身份保持与可懂度的影响）

| **代表声源**      | **缩放系数 s**               | **向量总模长**        | **残差模长**       | **ECAPA 身份相似度**                 | **WavLM 身份相似度**         | **假名化 CER**                 | **EOS 状态** |
| ----------------- | ---------------------------- | --------------------- | ------------------ | ------------------------------------ | ---------------------------- | ------------------------------ | ------------ |
| **F1 (少女高音)** | $0.50$ / $1.00$ / **1.25** | 17.05 / 17.40 / 17.63 | 1.75 / 3.50 / 4.37 | 0.7630 $\to$ 0.8237 $\to$ **0.8516** | 0.9495 / 0.9493 / **0.9670** | **0.0%** / **0.0%** / **0.0%** | NORMAL       |
| **M3 (中年低音)** | $0.50$ / $1.00$ / **1.25** | 16.93 / 17.33 / 17.67 | 2.51 / 5.03 / 6.29 | 0.6651 $\to$ 0.8336 $\to$ **0.8545** | 0.8881 / 0.9734 / **0.9762** | **0.0%** / **0.0%** / **0.0%** | NORMAL       |
| **XZ (中文女声)** | $0.50$ / $1.00$ / **1.25** | 17.25 / 17.98 / 18.47 | 2.58 / 5.17 / 6.46 | 0.7041 $\to$ 0.7874 $\to$ **0.8025** | 0.9679 / 0.9715 / **0.9788** | **0.0%** / **0.0%** / 9.8%     | NORMAL       |

### 6.3 C1 ~ C4 融合算子全量评测排行榜 (Stage A, N=96)

> 数据来源：`eval/p1_stage_a_report.json` & `eval/p2_remediation_report.json`（8 组声源对 × 3 插值点 × 4 配置 = 96 条探针母版）

| **配置** | **空间与插值定义**                                          | **Spearman ρ 单调性** | **假名 CER 均值**  | **CER ≤8% 合格率** | **双验证器同向率** | **近音高对残差模长恢复增益**  | **EOS 失败** |
| -------- | ----------------------------------------------------------- | --------------------- | ------------------ | ------------------ | ------------------ | ----------------------------- | ------------ |
| **C3**   | $\mu_{\text{pool}}$ **去均值 + Lerp + 残差恢复 ( $s=1.15$ )** | **1.0000**            | **2.03%** *(最优)* | 95.8%              | 91.7%              | **+28.3% (P1) ~ +42.5% (P2)** | **0 / 24**   |
| **C2**   | **Raw 空间 + Slerp + 算术均值恢复总模长**                   | **1.0000**            | 2.54%              | **100.0%**         | **95.8%** *(最优)* | 基准对照                      | **0 / 24**   |
| **C1**   | Raw 空间 + Lerp + 不恢复模长                                | 1.0000                | 2.34%              | 100.0%             | 83.3%              | 中点萎缩 32.1%                | 0 / 24       |
| **C4**   | $\mu_{\text{pool}}$ 去均值 + Slerp + 残差恢复               | 1.0000                | 7.83%              | 95.8%              | 87.5%              | +28.0%                        | 0 / 24       |

### 6.4 四维声学属性轴单调性验证与闭环校准

> 数据来源：`eval/attribute_axes_benchmark.json`（44 说话人岭回归拟合， $\beta \in \{-2.0, -1.0, 0.0, +1.0, +2.0\}$ 物理声学量实测）

| **属性轴名称**    | **对应物理声学指标 (Parselmouth)** | **β=−2.0** | **β=−1.0** | **β=0.0**  | **β=+1.0** | **β=+2.0** | **Spearman ∥ρ∥**  |
| ----------------- | ---------------------------------- | ---------- | ---------- | ---------- | ---------- | ---------- | ----------------- |
| **`pitch`**       | 中位基频 $F_0$ (Hz)                | 211.75 Hz  | 225.91 Hz  | 252.49 Hz  | 268.39 Hz  | 303.49 Hz  | **1.0000 (PASS)** |
| **`brightness`**  | 频谱质心 Spectral Centroid (Hz)    | 2718.95 Hz | 2761.84 Hz | 3144.95 Hz | 3320.95 Hz | 3364.42 Hz | **1.0000 (PASS)** |
| **`breathiness`** | 谐噪比 HNR 映射特征 (dB)           | 13.73 dB   | 13.96 dB   | 16.45 dB   | 17.24 dB   | 18.06 dB   | **1.0000 (PASS)** |
| **`formant`**     | 第一/二共振峰均值 (Hz)             | 1197.78 Hz | 1288.26 Hz | 1301.86 Hz | 1446.60 Hz | 1496.02 Hz | **1.0000 (PASS)** |

### 6.5 下游克隆参数终审：母版语种对照与 CFG 扫描

> 数据来源：`eval/voxcpm2_render_matrix_report.json`（VoxCPM2 48kHz 渲染矩阵，全量 Raw M7 身份保持度比值达 **90.90%**）

- **母版语种对照（`P3` 日语母版 `ja_ref` vs 中文母版 `zh_ref`）**：在下游 5 大场景渲染中，`ja_ref` 的身份保持度（Raw ECAPA `0.6355 ~ 0.7542`）全面高于 `zh_ref`（`0.5995 ~ 0.6757`），且假名 CER 显著更低（平静场景 `9.3%`，英语跨语种场景 `0.0%`），正式锁定 **`ja` 为默认母版语种**。
- **CFG 引导强度扫描（`2.0` vs `2.5` vs `3.0`）**：`cfg = 2.5` 在日语平静 2 与撒娇 2 场景下均实现 **`CER = 0.0%` 零错字** 与最高声学自然度（`MOS-proxy = 2.74 ~ 3.20`），正式锁定 **`cfg = 2.5` 为日语默认合成参数**。

## 7. 已知物理局限与后续演进路线 (Limitations & Roadmap)

作为一项深入声学表征底层的实验性工程，我们在研发与亲耳盲听测试中明确识别出以下两项关键物理局限，并制定了清晰的下一阶段攻关路线：

### 7.1 跨模型非对称采样率鸿沟与高频损耗分析

- **物理现象**：融合内核 `Qwen3-TTS-12Hz-1.7B-Base` 原生输出的母版音频（`master.wav`）采样率为 **24,000 Hz**（保留最高 12kHz 的高频人声泛音与空气感，听感通透干净）；而本地克隆后端 `VoxCPM2` 的 `AudioVAE V2` 采用「16kHz 编码输入 $\to$ 48kHz 解码输出」的非对称设计。
- **损耗机制**：若将 24kHz 母版在外部降采样为 16kHz 参考副本（切除 $\gt 7.5\text{ kHz}$ 频段），音频会出现明显的沉闷感（类似电话音质）；反之，若强行升采样至 48kHz 并施加动态响度压缩（`loudnorm`），则会抬高神经声码器底噪并在 VoxCPM2 内部重采样时引发高频混叠嘶嘶声（Hiss）。此外，VoxCPM2 GGUF 自身在多次采样间存在一定的底噪波动。
- **当前应对与演进方向**：工作台已将「24kHz 原生无损母版（不做激进 `loudnorm`）」设为默认资产规范，并在 Tab 2 支持直接使用 `Qwen3-TTS ICL`（同源 24kHz 零重采样损耗）或导出至支持高采样率参考音频的 **Fish Audio S2 Pro** 进行高品質渲染。

### 7.2 融合母版的情绪张力收敛现象与工程使用建议

- **物理现象**：当使用情绪极其饱满、表现力强烈的原始声源进行融合时，生成的融合母版虽然音色辨识度与清晰度良好，但**情绪起伏往往趋于平缓、偏中性朗读腔**。
- **核心成因**：
  1. **向量插值的方差收敛（Variance Collapse）**：在 2048 维说话人嵌入空间对多个说话人向量做加权插值，数学上会使特征向高密度流形中心收敛，从而平滑掉位于流形边缘的极端情绪微动态（如声门紧缩、剧烈呼吸与大幅基频跳变）。
  2. **初版母版的声学上下文约束（Prompt Deprivation）**：生成初版候选 $M_0$ 时处于 `x_vector_only_mode`，缺乏时序声学 Token（`ref_code`）引导，自回归解码器倾向于输出最大概率的平缓语调；而基于 $M_0$ 的自举 ICL（ $M_1$ ）虽显著提升了音质与跨句稳定性，但也会继承 $M_0$ 的平缓韵律。同时，在下游 `VoxCPM2` 的日语 `reference` 模式下，括号内的情绪标签会被当作普通文本读出，而 `ultimate` 模式仅适用于同语种短句续写。
- **当前实践建议**：
  - **创建母版阶段**：建议优先选用**吐字清晰、情绪稳定、无极端嘶吼或剧烈混响**的高信噪比录音作为融合源，并结合工作台 Tab 1 的 **`residual_boost` 残差强化系数** 与 **四维声学属性轴（`pitch` / `brightness` / `breathiness` / `formant`）** 微调音色张力。
  - **高表现力情绪渲染阶段**：日常对话与戏剧演出渲染时，建议通过 Tab 3 一键导出标准 24kHz 纯净融合母版包，交由支持台词内嵌情绪标签与强语气词控制的下游推理引擎（如 **Fish Audio S2 Pro**）进行情感演绎。

## 8. 开源许可与致谢 (License & Acknowledgments)

本项目代码采用 **Apache-2.0** 协议开源。项目研发过程中深度受益于以下开源模型与工具库，特此致谢：

- **[QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)**：提供强大的 12Hz 多码本语音表征与显式说话人嵌入基座；
- **[OpenBMB/VoxCPM](https://github.com/OpenBMB/VoxCPM)** 与 **[tc-mb/llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni)**：提供 Voice Design 合成声源生产与 48kHz GGUF 零样本克隆推理支持；
- **[Fish Audio (Fish Speech S2 Pro)](https://github.com/fishaudio/fish-speech)**：提供高表现力多语言/多情绪推理后端生态；
- **[SpeechBrain (ECAPA-TDNN)](https://github.com/speechbrain/speechbrain)** 与 **[Microsoft WavLM](https://huggingface.co/microsoft/wavlm-base-plus-sv)**：提供独立双说话人验证度量空间；
- **[SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)** 与 **[Praat / Parselmouth](https://github.com/YannickJadoul/Parselmouth)**：提供高精度 ASR 可懂度质检与物理声学特征分析。
