# Ambient-ASR

**面向全天候随身录音设备的离线高精度语音转录、说话人分离与开放集声纹记忆系统**

### 项目背景：为什么做 Ambient-ASR？

近年来，越来越多的**全天候随身录音与穿戴式设备**开始普及——包括 **Apple Watch、迷你领夹麦、录音豆（AI 录音胶囊/徽章）、智能眼镜** 等，“全天候记录生活中的对话与灵感”正在成为日常。

然而，这类**全天候环境录音（Ambient Recording）**的声学条件，和传统的“会议室桌面录音”或“播客近讲”完全不在一个难度量级上：
* 设备贴近手腕、衣领或镜腿，伴随衣物摩擦、风噪以及户外街区、地铁、商场、餐厅等强背景噪音；
* 动辄数小时的连续录音里，夹杂着长时间静音、突发的多人快速插话、远场路人寒暄以及地铁报站/叫号广播；
* 直接套用常规开源转录脚本或普通会议转写方案，往往会出现**远场弱音大量漏句、白噪音强行编造幻觉文字、说话人频繁张冠李戴、跨天声纹越用越脏**等情况，真实可用率并不高。

**Ambient-ASR** 正是为了解决“全天候随身硬件在真实复杂日常环境下的高质量转录与认人”而打造的一套**100% 本地离线闭环方案**——把语音活动检测、零 `pyannote` 声学分人、8.3B 大模型双通道共识识别、字级对齐拆句与开放集多原型声纹记忆打通成一条可直接落地的生产流水线。

---

## 一、 常规基础方案的痛点与我们的解决思路

在真实日常长录音（数小时连续录制、含大量静音、远场路人、背景广播和多人快速插话）中，直接套用常见开源方案往往会遇到五个典型问题。以下是我们在多轮实测中总结出的痛点与对应的工程解法：

| 常见基础方案的痛点 | 问题表现 | Ambient-ASR 的解决思路 |
| :--- | :--- | :--- |
| **1. 先按声纹切段再送去 ASR** | 传统管线先用说话人分离切出 1~3 秒碎片段再分别识别，导致语音大模型丢失上下文，字错率飙升、短句吞字。 | **“先完整识，后按字拆”**：`FSMN-VAD` 保留完整语音段（最长 30s + 250ms 边缘）送入 ASR 保证语义连贯；标点后再用 `Qwen3-ForcedAligner-0.6B` 对齐字级时间戳，通过**字级 + 子句级双层 Viterbi 解码**精确拆出段内多人交替插话。 |
| **2. 标准 `pyannote` 在嘈杂中文下易串人/吞句** | `pyannote.audio community-1` 在高难多人与稀疏长录音中吞句率高达 `40.0%`，带说话人串联错率（`Orig16 cpCER`）达 `74.72%`。 | **零 `pyannote` 的 `DiariZen-v2` + 双声纹谱聚类**：采用精简纯 PyTorch 版 `DiariZen-v2`（默认 `FP32` 防稀疏时段漂移）+ `ERes2NetV2 & CAM++` 双声纹协同嵌入 + 特征值比值谱聚类 + 纯 NumPy 轨迹重建，将同基准 `Orig16 cpCER` 降至 **`56.64%`**，吞句率降至 **`12.7%`**，人数误判 MAE 低至 **`0.06`**。 |
| **3. 大模型白噪音“脑补幻觉” & 轻模型吞字复读** | 自回归 LLM 底座遇到翻包、车流白噪音会强行编造文字；输入法/轻量联合模型则容易在远场弱音下大量漏句或陷入复读循环。 | **两阶段批解码 + 双通道 MBR + 双架构 Token-ROVER + 可回溯门控**：先批量跑完 1.4GB Encoder 并释放显存，再分桶批解码；仅对低把握片段（`sc < -0.22`）补跑 `80Hz 高通 + AGC` 做 **MBR（最小贝叶斯风险）** 共识；可选接入 `Qwen3-ASR-1.7B` 做相似度门控的词元级 `Token-ROVER` 融合；最后由 `NoiseGate` 拦截纯噪幻觉并全部保留至 `filtered_segments` 供随时回溯。 |
| **4. 通用 LLM 全文润色改写“越改越错”** | 直接让大模型重写或用书面语 GEC 模型纠错，容易擅自删掉“嗯/啊”语气词并把口语改写为书面语。 | **无损标点 + 安全数字 ITN + 护栏补丁**：默认仅使用 `CT-Transformer` 零字损加标点与正则保护型 `Safe ITN`（将 `十五号线` 规范为 `15号线`，同时保护 `七八桌 / 十分 / 一二三四五六`）；仅在显式开启 `--post-llm` 时允许输出带**核心拼音相似度护栏（`>= 0.65`）且至少 2 字**的极小 JSON 同音补丁。 |
| **5. 单向量硬阈值声纹库“越用越脏”** | 传统声纹库每人只存一个平均向量，遇上路人、店员或地铁/餐厅广播极易误合并，逐渐污染亲友核心声纹。 | **开放集多原型记忆 + AS-Norm + 广播隔离**：每人保留最多 54 个高多样性双声纹原型；引入 `Clean-Cohort AS-Norm` 打分（实测将开放集 AUC 从 `0.6622` 提至 **`0.8344`**，陌生人误接受率 `UnkFAR` 从 `38.9%` 降至 **`8.0%`**）；内置 5 类公共广播自动隔离，并通过 `Must-Not-Link`（同文件互斥）聚类实现跨会话安全发现与命名注册。 |

---

## 二、 与常见方案的定位差异

| 维度 | 常规 Whisper + pyannote 脚本 | 商业云端会议转写 API | **Ambient-ASR** |
| :--- | :--- | :--- | :--- |
| **适用场景** | 安静室内、麦克风近讲 | 会议室、在线会议录音 | **全天日常随身录音、嘈杂户外/地铁/餐馆、多人交谈** |
| **数据隐私** | 本地离线 | 需上传音频至第三方云端 | **100% 本地离线推理与本地声纹存储** |
| **声纹记忆** | 仅单文件内编号（`SPEAKER_00`） | 需提前手动上传固定声纹，无开放集抗污染 | **跨多天多会话积累、AS-Norm 拒识路人、广播自动隔离** |
| **防幻觉与可回溯** | 依赖基础 VAD，噪音段常直接丢弃或乱出字 | 黑盒过滤 | **跨模型防噪门控，被拦截碎片完整写入 `filtered_segments` 可查** |
| **多人段内切分** | 句级粗糙切分或事前按轨切碎 | 依赖云端模型 | **先完整转写，再通过 ForcedAligner + 双层 Viterbi 按字精切** |

---

## 三、 整体处理流水线

```text
原始长音频 (.wav)
  │
  ├─ [1] FSMN-VAD 语音活动检测
  │      └─ 合并短停顿、保留最长 30s 完整语音段（边缘各扩展 250ms），避免事前切碎破坏语境
  │
  ├─ [2] DiariZen-v2 + 双声纹声学分人 (diarizen_pipeline.py)
  │      ├─ 纯 PyTorch DiariZen-v2 (FP32, step=3.2s) + ERes2NetV2 & CAM++ 联合嵌入
  │      └─ 特征值比值谱聚类 + 纯 NumPy 帧级轨迹重建（零 pyannote 默认依赖）
  │
  ├─ [3] 高精度 ASR 与防噪门控 (firered_llm_pipeline.py)
  │      ├─ FireRedASR2-LLM (8.3B) 两阶段分桶批解码 (raw + 低把握片段 hp80/agc N-Best MBR)
  │      ├─ 可选 Qwen3-ASR-1.7B 相似度门控 Token-ROVER 双架构融合
  │      └─ 跨模型静音与机械循环幻觉门控 (filtered_segments 完整留存)
  │
  ├─ [4] 后处理与字级精切 (postproc_pipeline.py + diarizen_pipeline.py)
  │      ├─ CT-Transformer 零字损标点恢复 + Safe ITN 安全数字规范化
  │      └─ Qwen3-ForcedAligner-0.6B 字词级时间对齐 + 字级/子句级双层 Viterbi 拆句
  │
  └─ [5] 开放集多原型声纹记忆闭环 (tools/speaker_memory.py + speaker_turn_matcher.py)
         ├─ ERes2NetV2 + CAM++ 分数融合 + Clean-Cohort AS-Norm 拒识陌生人
         ├─ 5 类公共广播自动隔离（地铁 / 餐厅叫号 / 导航车机 / 电台媒体 / 商场提示）
         └─ 离散陌生人语音池跨天聚类 -> CLI 发现/命名注册 (enroll) -> 自动刷新历史对话
```

---

## 四、 目录结构

```text
ambient-asr/
├── run_transcription_v2.py        # 端到端单文件/目录转录主入口
├── stage_batch_runner.py          # 四阶段批量 CUDA 加速运行器（大模型单次加载）
├── diarizen_pipeline.py           # 零 pyannote 分人 + ForcedAligner 双层 Viterbi 切句
├── firered_llm_pipeline.py        # FireRedASR2-LLM (8.3B) + MBR + Token-ROVER + 噪声门控
├── postproc_pipeline.py           # CT-Transformer 标点 + Safe ITN + 可选 LLM 上下文补丁
├── requirements-pipeline.txt      # Python 核心依赖清单
├── tools/
│   ├── speaker_memory.py          # 多原型开放集声纹记忆引擎 (AS-Norm + Must-Not-Link 聚类)
│   ├── speaker_turn_matcher.py    # 话轮级匹配、广播分类、混音二次拆句与注册
│   ├── speaker_review.py          # 跨会话聚类确认与原子刷新脚本
│   ├── speaker_cli.py             # 无头声纹发现、离散搜索与命名注册 CLI
│   └── summarize_v2_output.py     # 转录结果批量统计摘要工具
├── third_party/
│   ├── diarizen_lean/             # 精简纯 PyTorch DiariZen-v2 模型代码
│   └── fireredasr2s/              # 精简 FireRedASR2 推理代码 (Apache-2.0)
└── tests/
    ├── test_pipeline_core.py      # 核心链路、Token-ROVER、噪声门控与安全单元测试
    └── test_speaker_memory_v3.py  # 声纹记忆、AS-Norm 与离散池注册闭环测试
```

---

## 五、 依赖模型与硬件要求

* **硬件建议**：本地运行 `FireRedASR2-LLM (8.3B)` 主干模型推荐 **16 GB 及以上显存** 的 NVIDIA GPU（如 RTX 4060 Ti 16G / 5060 Ti 16G / A10G / L4）。
* **模型清单**（运行时自动从 ModelScope / HuggingFace 拉取，或优先读取本地缓存；亦可通过环境变量覆盖路径）：
  1. **VAD**：`iic/speech_fsmn_vad_zh-cn-16k-common-pytorch`（ModelScope）
  2. **说话人分离**：`BUT-FIT/diarizen-wavlm-large-s80-md-v2`（HuggingFace，可通过 `DIARIZEN_MODEL` 指定）
  3. **双声纹嵌入**：`iic/speech_eres2netv2_sv_zh-cn_16k-common` 与 `iic/speech_campplus_sv_zh-cn_16k-common`（ModelScope）
  4. **主语音识别**：`FireRedASR2-LLM`（可通过 `FIRERED_LLM_MODEL_DIR` 或 `--firered-llm-model` 指定）
  5. **字级时间对齐**：`Qwen/Qwen3-ForcedAligner-0.6B`（可通过 `QWEN_ALIGN_MODEL` 指定）
  6. **标点恢复**：`iic/punc_ct-transformer_cn-en-common-vocab471067-large`（ModelScope）
  7. **可选模型**：`Qwen/Qwen3-ASR-1.7B`（双架构融合）、`Qwen/Qwen3-8B-FP8`（启用 `--post-llm qwen3-8b-fp8` 时）

---

## 六、 快速开始（完整闭环使用指南）

### 1. 安装环境

建议使用 Python 3.10+ 虚拟环境，先安装对应 CUDA 版本的 PyTorch，再安装流水线依赖：

```bash
pip install -r requirements-pipeline.txt
```

### 2. 第一步：运行长音频转录

处理单个 `.wav` 文件或整个目录：

```bash
python run_transcription_v2.py \
  --input path/to/audio_or_folder \
  --output output \
  --memory speaker_memory_v2 \
  --no-confirm
```

每次处理会在输出目录生成 5 个结构化结果文件：
* `*_dialogue.md`：可读的带时间戳对话稿（末尾附带被门控拦截的 `filtered_segments` 清单，方便核查）
* `*_dialogue.json`：完整结构化对话轮次与元数据
* `*_speakers.json`：本场说话人统计与代表句
* `*_tracks.json`：底层声学分人时间轨迹
* `*_manifest.json`：流水线版本、运行参数与各阶段耗时

如果需要一次性批量处理大量文件，建议使用四阶段批处理调度器（每个大模型只加载一次）：

```bash
python stage_batch_runner.py --help
```

### 3. 第二步：发现重复陌生人并注册声纹

新录音里未被已知人物命中的清晰长句，会自动积累进离散声纹池并生成待确认队列：

1. **扫描重复出现的未命名说话人**：
   ```bash
   python tools/speaker_cli.py --memory-dir speaker_memory_v2 --final-out output discover
   ```
2. **为常驻说话人命名建档**（建档后会自动回填刷新历史输出文件）：
   ```bash
   python tools/speaker_cli.py --memory-dir speaker_memory_v2 --final-out output enroll \
     --candidate-id "候选声音1" --name "Alice"
   ```
3. **或使用交互式确认脚本**逐个核对与刷新：
   ```bash
   python tools/speaker_review.py --final-out output --memory speaker_memory_v2
   ```

下次再对新音频运行 `run_transcription_v2.py` 时，系统就会自动识别出已注册的 `Alice`。

---

## 七、 常用参数速查

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--asr` | `auto` | ASR 模式：`auto` / `firered-max` / `firered-llm` |
| `--diarizer` | `diarizen` | 分人后端：`diarizen`（默认，零 pyannote）或 `pyannote`（旧版兼容） |
| `--diar-step` | `3.2` | DiariZen 滑动窗口步长（秒） |
| `--diar-bf16` | 关闭 (`FP32`) | 开启 BF16 半精度（稀疏长音频建议保持默认 FP32） |
| `--num-speakers` | `0` | 固定说话人数；`0` 为谱聚类自动估计 |
| `--noise-gate` | `balanced` | 噪音幻觉过滤：`balanced`（默认）/ `strict` / `off` |
| `--post-llm` | `off` | 可选后处理同音补丁大模型：`off` / `qwen3-8b-fp8` |
| `--no-align` | 关闭 | 跳过 `Qwen3-ForcedAligner-0.6B` 字级拆句 |
| `--no-memory` / `--no-memory-save` | 关闭 | 禁用声纹记忆 / 仅识别不写入复核队列 |

---

## 八、 运行单元测试

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 九、 开源协议

* 本项目主体代码采用 [MIT License](LICENSE)。
* `third_party/` 目录下的第三方组件保留各自原始开源协议（详见对应子目录内的 `LICENSE` 文件）。
