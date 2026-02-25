# FinVoc2Vec 使用示例

## 示例 1: 处理单个音频文件

```bash
python finvoc2vec_mp3.py --input test.mp3
```

结果会保存在 `./output/test.npy`

## 示例 2: 指定输出目录

```bash
python finvoc2vec_mp3.py --input audio.mp3 --out_dir ./results
```

## 示例 3: 强制使用 CPU

```bash
python finvoc2vec_mp3.py --input audio.mp3 --device cpu
```

## 示例 4: 批量处理

1. 创建音频目录并放入 mp3 文件：
```bash
mkdir audio
# 将你的 mp3 文件放入 audio 目录
```

2. 编辑 `finvoc2vec.py` 配置：
```python
audio_dir = "./audio"
out_dir = "./output"
```

3. 运行批量处理：
```bash
python finvoc2vec.py
```

## 示例 5: 处理整个目录

```bash
python finvoc2vec_mp3.py --input ./audio_folder --out_dir ./output
```

## 示例 6: 结果写入 Excel

```bash
python finvoc2vec_mp3.py \
    --input audio.mp3 \
    --xlsx results.xlsx \
    --xlsx_key_col 文件名
```

## 读取结果

### 方法 1: 直接打开 CSV（推荐）

用 Excel 或任何文本编辑器打开 `output/audio_name.csv`：

```csv
文件名,negative,neutral,positive,预测
audio_name,0.1234,0.5678,0.3088,neutral
```

### 方法 2: 使用 Python 读取 CSV

```python
import pandas as pd

# 读取单个结果
df = pd.read_csv("output/audio.csv")
print(df)

# 读取合并后的总表
summary = pd.read_csv("output/results_summary.csv")
print(summary.head())

# 筛选特定情感
positive_only = summary[summary['预测'] == 'positive']
print(f"积极情感的音频: {len(positive_only)} 个")
```

### 方法 3: 读取 NPY 文件（备用）

```python
import numpy as np

result = np.load("output/audio.npy")
negative, neutral, positive = result

print(f"消极: {negative:.4f}")
print(f"中性: {neutral:.4f}")
print(f"积极: {positive:.4f}")

# 获取预测
labels = ["negative", "neutral", "positive"]
predicted = labels[np.argmax(result)]
print(f"预测: {predicted}")
```

---

## 合并所有结果

```bash
python merge_results.py
```

这会生成 `output/results_summary.csv`，包含所有音频的分析结果。

---

## 增量处理

### 示例 7: 继续未完成的批量处理

```bash
# 程序会自动跳过已处理的文件
python finvoc2vec.py
```

### 示例 8: 重新处理所有文件

```bash
python finvoc2vec_mp3.py --input ./audio --no_skip_existing
```

