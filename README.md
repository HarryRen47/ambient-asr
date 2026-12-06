# Ambient-ASR: 长音频语音转录与开放集声纹记忆系统

面向日常近场/环境长音频（如智能手表、随身录音设备、多人日常交谈与会议录音）的离线端到端中文及中英混排语音转录、说话人分离与跨会话声纹记忆系统。

---

## 核心闭环架构

```text
原始长音频 (.wav)
  │
  ├─ [1] FSMN-VAD 语音活动检测
  │      └─ 切出完整语音段（保留语义上下文，避免事前按说话人切碎导致丢字）
  │
  ├─ [2] DiariZen-v2 + 双声纹声学分人 (diarizen_pipeline.py)
  │      ├─ 纯 PyTorch DiariZen-v2 (FP32) + ERes2NetV2 & CAM++ 协同嵌入
  │      └─ 特征值比值谱聚类 + 纯 NumPy 帧级轨迹重建（零 pyannote 默认依赖）
  │
  ├─ [3] 双架构高精度 ASR 与防噪门控 (firered_llm_pipeline.py)
  │      ├─ FireRedASR2-LLM (8.3B) 两阶段分桶批解码 (raw + hp80/agc N-Best MBR)
  │      ├─ 可选 Qwen3-ASR-1.7B 相似度门控 Token-ROVER 双架构融合
  │      └─ 跨模型静音与机械循环幻觉门控 (filtered_segments 可完整回溯)
  │
  ├─ [4] 文本后处理与字级精切 (postproc_pipeline.py + diarizen_pipeline.py)
  │      ├─ CT-Transformer 标点恢复 + 安全中文逆文本规范化 (Safe ITN)
  │      └─ Qwen3-ForcedAligner-0.6B 字词级时间戳对齐 + 字级/子句级双层 Viterbi 拆句
  │
  └─ [5] 开放集多原型声纹记忆闭环 (tools/speaker_memory.py + speaker_turn_matcher.py)
         ├─ ERes2NetV2 + CAM++ 分数融合 + Clean-Cohort AS-Norm 拒识保护
         ├─ 公共广播（地铁/餐厅叫号/导航/电台/商场）自动分类隔离
         └─ 离散陌生人语音池聚类发现 -> 命名注册 (enroll) -> 跨文件自动刷新与持续认人
```

---

## 目录结构

```text
ambient-asr/
├── run_transcription_v2.py        # 端到端单文件/目录转录主入口
├── stage_batch_runner.py          # 四阶段批量 CUDA 加速运行器（大模型单次加载）
├── diarizen_pipeline.py           # 零 pyannote 分人 + ForcedAligner 双层 Viterbi 切句
├── firered_llm_pipeline.py        # FireRedASR2-LLM (8.3B) + MBR + Token-ROVER + 噪声门控
├── postproc_pipeline.py           # CT-Transformer 标点 + Safe ITN + 可选 LLM 上下文补丁
├── requirements-pipeline.txt      # Python 依赖清单
├── tools/
│   ├── speaker_memory.py          # 多原型开放集声纹记忆引擎 (AS-Norm + Must-Not-Link 聚类)
│   ├── speaker_turn_matcher.py    # 话轮级双门限匹配、广播分类、混音二次拆句与注册
│   ├── speaker_review.py          # 跨会话聚类确认与原子刷新脚本
│   ├── speaker_cli.py             # 无头声纹发现、检索与命名注册 CLI
│   └── summarize_v2_output.py     # 转录结果批量统计摘要工具
├── third_party/
│   ├── diarizen_lean/             # 精简纯 PyTorch DiariZen-v2 模型代码
│   └── fireredasr2s/              # 精简 FireRedASR2 推理代码 (Apache-2.0)
└── tests/
    ├── test_pipeline_core.py      # 核心链路、Token-ROVER、噪声门控与安全单元测试
    └── test_speaker_memory_v3.py  # 声纹记忆、AS-Norm 与离散池注册闭环测试
```

---

## 依赖模型清单

运行时会自动从 HuggingFace / ModelScope 下载或优先读取本地缓存（可通过环境变量或参数指定路径）：

1. **VAD**：`iic/speech_fsmn_vad_zh-cn-16k-common-pytorch`（ModelScope）
2. **说话人分离**：`BUT-FIT/diarizen-wavlm-large-s80-md-v2`（HuggingFace，可通过 `DIARIZEN_MODEL` 指定）
3. **双声纹嵌入**：`iic/speech_eres2netv2_sv_zh-cn_16k-common` 与 `iic/speech_campplus_sv_zh-cn_16k-common`（ModelScope）
4. **主语音识别**：`FireRedASR2-LLM`（可通过 `FIRERED_LLM_MODEL_DIR` 或 `--firered-llm-model` 指定）
5. **字级时间戳对齐**：`Qwen/Qwen3-ForcedAligner-0.6B`（可通过 `QWEN_ALIGN_MODEL` 指定）
6. **标点恢复**：`iic/punc_ct-transformer_cn-en-common-vocab471067-large`（ModelScope）
7. **可选辅助模型**：`Qwen/Qwen3-ASR-1.7B`、`Qwen/Qwen3-8B-FP8`（启用 `--post-llm qwen3-8b-fp8` 时）

> 硬件建议：本地运行 `FireRedASR2-LLM (8.3B)` 推荐 **16 GB 及以上显存** 的 NVIDIA GPU（如 RTX 4060 Ti 16G / 5060 Ti 16G / A10G / L4）。

---

## 快速开始（完整闭环）

### 1. 安装环境

建议使用 Python 3.10+ 虚拟环境并安装与自己 CUDA 版本匹配的 PyTorch，随后安装核心依赖：

```bash
pip install -r requirements-pipeline.txt
```

### 2. 运行端到端转录（Step 1）

处理单个 `.wav` 文件或整个文件夹：

```bash
python run_transcription_v2.py \
  --input path/to/audio_or_folder \
  --output output \
  --memory speaker_memory_v2 \
  --no-confirm
```

每次处理会在输出目录生成 5 个文件：
- `*_dialogue.md`：可读的带时间戳对话文本（末尾附带可回溯的 `filtered_segments` 过滤记录）
- `*_dialogue.json`：结构化对话轮次与元数据
- `*_speakers.json`：当前音频中各说话人统计与代表句
- `*_tracks.json`：底层声学分人时间轨迹
- `*_manifest.json`：运行参数、版本与各阶段耗时

如需批量高效处理多个文件（所有大模型只加载一次），可使用四阶段批处理运行器：

```bash
python stage_batch_runner.py --help
```

### 3. 发现重复陌生人并注册声纹（Step 2）

新音频里未匹配到已知身份的清晰长句，会自动进入离散声纹池并生成复核队列。

1. **扫描重复出现的未命名说话人**：
   ```bash
   python tools/speaker_cli.py --memory-dir speaker_memory_v2 --final-out output discover
   ```
2. **为某位常驻说话人命名并建档**（会自动回填刷新历史输出文件）：
   ```bash
   python tools/speaker_cli.py --memory-dir speaker_memory_v2 --final-out output enroll \
     --candidate-id "候选声音1" --name "Alice"
   ```
3. **或使用交互式确认脚本**逐个听句确认与刷新：
   ```bash
   python tools/speaker_review.py --final-out output --memory speaker_memory_v2
   ```

下次再运行 `run_transcription_v2.py` 转录新音频时，系统便会自动识别出已建档的 `Alice`。

---

## 运行单元测试

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 开源协议

- 本项目主体代码采用 [MIT License](LICENSE)。
- `third_party/` 目录下的第三方组件保留各自原始开源协议（详见对应子目录内的 `LICENSE` 文件）。
