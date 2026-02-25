# FinVoc2Vec 快速开始指南

## 🎯 三步开始使用

### 第 1 步：测试环境

```bash
python test_setup.py
```

这会检查所有依赖、GPU、模型文件等。如果全部通过，就可以开始使用了。

### 第 2 步：处理音频

```bash
python finvoc2vec_mp3.py --input your_audio.mp3
```

结果会保存在 `./output/your_audio.npy`

### 第 3 步：查看结果

每个音频会生成一个 CSV 文件，可以直接用 Excel 打开：

```csv
文件名,negative,neutral,positive,预测
your_audio,0.1234,0.5678,0.3088,neutral
```

合并所有结果：

```bash
python merge_results.py
```

这会生成 `output/results_summary.csv`，包含所有音频的分析结果。

---

## 📁 项目结构（已清理）

```
FinVoc2Vec/
├── finvoc2vec_pretrained/    # 预训练模型（已下载）
│   ├── config.json
│   ├── model.safetensors     # 模型权重 (1.2GB)
│   ├── finvoc2vec_config.py
│   ├── finvoc2vec_model.py
│   └── preprocessor_config.json
├── finvoc2vec_mp3.py         # 主处理脚本 ⭐
├── finvoc2vec.py             # 批量处理脚本
├── test_setup.py             # 环境测试 ⭐
├── test_gpu.py               # GPU 测试
├── EXAMPLES.md               # 使用示例
└── README.md                 # 完整文档
```

---

## 🚀 常用命令

### 处理单个文件
```bash
python finvoc2vec_mp3.py --input audio.mp3
```

### 处理整个目录
```bash
python finvoc2vec_mp3.py --input ./audio_folder
```

### 指定输出目录
```bash
python finvoc2vec_mp3.py --input audio.mp3 --out_dir ./results
```

### 强制使用 CPU
```bash
python finvoc2vec_mp3.py --input audio.mp3 --device cpu
```

### 批量处理
1. 编辑 `finvoc2vec.py` 中的路径
2. 运行 `python finvoc2vec.py`

---

## ⚙️ 默认配置

- **模型目录**: `./finvoc2vec_pretrained`
- **输出目录**: `./output`
- **设备**: 自动检测（优先 GPU）
- **采样率**: 16000 Hz

---

## ❓ 遇到问题？

### 1. 运行环境测试
```bash
python test_setup.py
```

### 2. 检查 GPU
```bash
python test_gpu.py
```

### 3. 查看示例
```bash
# 查看 EXAMPLES.md 文件
```

### 4. 常见错误

**找不到模型文件**
- 确保 `finvoc2vec_pretrained` 目录存在
- 确保包含 `model.safetensors` 文件

**找不到 ffmpeg**
- 运行 `winget install ffmpeg`

**CUDA out of memory**
- 使用 `--device cpu`

---

## 📊 输出说明

每个音频文件会生成两个文件：

1. **CSV 文件**（推荐）- 可用 Excel 直接打开
   - 包含: 文件名, negative, neutral, positive, 预测

2. **NPY 文件**（备用）- NumPy 数组格式

### 合并结果

```bash
python merge_results.py
```

生成 `output/results_summary.csv`，包含所有结果。

---

## 🔄 增量模式（默认开启）

程序会自动跳过已处理的文件，可以随时中断和继续：

```bash
# 继续处理（跳过已完成的）
python finvoc2vec.py

# 重新处理所有文件
python finvoc2vec_mp3.py --input ./audio --no_skip_existing
```

---

## 🎉 开始使用

```bash
# 1. 测试环境
python test_setup.py

# 2. 处理音频
python finvoc2vec_mp3.py --input your_audio.mp3

# 3. 完成！
```

