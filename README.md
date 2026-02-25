# FinVoc2Vec - 金融语音情感分析

基于 Wav2Vec2 的金融语音情感分析模型，识别音频中的情感倾向（积极/中性/消极）。

**模型来源**: [waiv/FinVoc2Vec](https://huggingface.co/waiv/FinVoc2Vec)

---

## 快速开始

### 1. 验证环境

```bash
python test_gpu.py
```

### 2. 处理单个音频文件

```bash
python finvoc2vec_mp3.py --input your_audio.mp3
```

输出会保存在 `./output/` 目录。

### 3. 批量处理

编辑 `finvoc2vec.py` 中的路径配置，然后运行：

```bash
python finvoc2vec.py
```

---

## 安装依赖

```bash
pip install torch transformers safetensors numpy pandas openpyxl
```

**注意**: 
- PyTorch 需要根据你的 CUDA 版本安装，访问 https://pytorch.org/
- 需要安装 ffmpeg 来处理 mp3 文件: `winget install ffmpeg`

---

## 使用说明

### 命令行参数

```bash
python finvoc2vec_mp3.py \
    --input audio.mp3              # 输入文件或目录（必需）
    --model_dir ./finvoc2vec_pretrained  # 模型目录（默认）
    --out_dir ./output             # 输出目录（默认）
    --device auto                  # 设备: auto/cpu/cuda（默认 auto）
    --use_logits                   # 使用 logits 输出（推荐）
```

### 批量处理配置

编辑 `finvoc2vec.py` 中的配置：

```python
model_dir = "./finvoc2vec_pretrained"  # 模型目录
audio_dir = "./audio"                  # 音频目录
out_dir = "./output"                   # 输出目录
xlsx_file = None                       # 可选: Excel 文件
```

### 增量模式（默认开启）

程序会自动跳过已处理的文件，可以随时中断和继续：

```bash
# 处理会自动跳过已存在的结果
python finvoc2vec.py

# 如果需要重新处理所有文件
python finvoc2vec_mp3.py --input ./audio --no_skip_existing
```

---

## 输出格式

每个音频文件会生成两个文件：

1. **CSV 文件**（推荐，易读）：
   - 文件名: `audio_name.csv`
   - 包含列: 文件名, negative, neutral, positive, 预测
   - 可用 Excel 或文本编辑器直接打开

2. **NPY 文件**（备用）：
   - 文件名: `audio_name.npy`
   - 包含 3 维向量 `[negative, neutral, positive]`

### 合并所有结果

```bash
python merge_results.py
```

这会将所有 CSV 文件合并为 `output/results_summary.csv`

---

## 项目结构

```
FinVoc2Vec/
├── finvoc2vec_pretrained/    # 预训练模型（已下载）
│   ├── config.json
│   ├── model.safetensors
│   ├── finvoc2vec_config.py
│   ├── finvoc2vec_model.py
│   └── preprocessor_config.json
├── finvoc2vec_mp3.py         # 主处理脚本
├── finvoc2vec.py             # 批量处理脚本
├── test_gpu.py               # GPU 测试
└── README.md                 # 本文件
```

---

## 常见问题

**Q: CUDA out of memory**  
A: 使用 `--device cpu` 强制使用 CPU

**Q: 找不到 ffmpeg**  
A: 运行 `winget install ffmpeg` 安装

**Q: 模型加载失败**  
A: 确保 `finvoc2vec_pretrained` 目录存在且包含所有必需文件

---

## 模型信息

- **基础模型**: Wav2Vec2-Large-XLSR-53
- **输出**: 3 分类（negative, neutral, positive）
- **采样率**: 16000 Hz
- **模型大小**: 约 1.2GB
