"""
测试 FinVoc2Vec 是否可以正常运行
"""
import os
import sys

print("=" * 60)
print("FinVoc2Vec 环境检查")
print("=" * 60)

# 1. 检查 Python 版本
print(f"\n1. Python 版本: {sys.version.split()[0]}")

# 2. 检查依赖
print("\n2. 检查依赖包...")
required_packages = {
    "torch": "PyTorch",
    "transformers": "Transformers",
    "safetensors": "SafeTensors",
    "numpy": "NumPy",
    "pandas": "Pandas",
    "openpyxl": "OpenPyXL",
}

missing = []
for package, name in required_packages.items():
    try:
        __import__(package)
        print(f"   ✓ {name}")
    except ImportError:
        print(f"   ✗ {name} (未安装)")
        missing.append(package)

if missing:
    print(f"\n缺少依赖: {', '.join(missing)}")
    print("请运行: pip install " + " ".join(missing))
    sys.exit(1)

# 3. 检查 GPU
print("\n3. GPU 检查...")
import torch
if torch.cuda.is_available():
    print(f"   ✓ CUDA 可用")
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
else:
    print(f"   ⚠ CUDA 不可用，将使用 CPU")

# 4. 检查模型目录
print("\n4. 检查模型文件...")
model_dir = "./finvoc2vec_pretrained"
required_files = [
    "config.json",
    "model.safetensors",
    "finvoc2vec_config.py",
    "finvoc2vec_model.py",
    "preprocessor_config.json",
]

if not os.path.exists(model_dir):
    print(f"   ✗ 模型目录不存在: {model_dir}")
    print("   请确保已下载预训练模型")
    sys.exit(1)

all_ok = True
for file in required_files:
    path = os.path.join(model_dir, file)
    if os.path.exists(path):
        print(f"   ✓ {file}")
    else:
        print(f"   ✗ {file} (缺失)")
        all_ok = False

if not all_ok:
    print("\n模型文件不完整，请重新下载")
    sys.exit(1)

# 5. 检查 ffmpeg
print("\n5. 检查 ffmpeg...")
import subprocess
try:
    result = subprocess.run(
        ["ffmpeg", "-version"],
        capture_output=True,
        text=True,
        timeout=5
    )
    if result.returncode == 0:
        version = result.stdout.split('\n')[0]
        print(f"   ✓ {version}")
    else:
        print(f"   ✗ ffmpeg 未正确安装")
except FileNotFoundError:
    print(f"   ✗ ffmpeg 未安装")
    print("   请运行: winget install ffmpeg")
except Exception as e:
    print(f"   ⚠ 无法检测 ffmpeg: {e}")

# 6. 测试模型加载
print("\n6. 测试模型加载...")
try:
    sys.path.insert(0, model_dir)
    from finvoc2vec_config import FinVoc2VecConfig
    from finvoc2vec_model import FinVoc2Vec
    from transformers import Wav2Vec2FeatureExtractor
    
    config = FinVoc2VecConfig.from_pretrained(model_dir)
    print(f"   ✓ 配置加载成功")
    
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    print(f"   ✓ 特征提取器加载成功")
    
    model = FinVoc2Vec(config)
    print(f"   ✓ 模型结构创建成功")
    
    # 加载权重
    from safetensors.torch import load_file
    state_dict = load_file(os.path.join(model_dir, "model.safetensors"))
    model.load_state_dict(state_dict)
    print(f"   ✓ 模型权重加载成功")
    
    # 测试前向传播
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    
    dummy_input = torch.randn(1, 16000).to(device)
    with torch.no_grad():
        outputs = model(dummy_input, return_dict=True)
    
    print(f"   ✓ 模型推理测试成功")
    print(f"   输出形状: {outputs['logits'].shape}")
    
except Exception as e:
    print(f"   ✗ 模型加载失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("✓ 所有检查通过！可以开始使用")
print("=" * 60)
print("\n运行示例:")
print("  python finvoc2vec_mp3.py --input your_audio.mp3")
print("\n查看更多示例:")
print("  查看 EXAMPLES.md 文件")

