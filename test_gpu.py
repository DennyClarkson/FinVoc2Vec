"""
测试 GPU 配置
"""
import torch

print("=" * 60)
print("PyTorch 和 CUDA 配置检查")
print("=" * 60)

print(f"\nPyTorch 版本: {torch.__version__}")
print(f"CUDA 是否可用: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA 版本: {torch.version.cuda}")
    print(f"GPU 数量: {torch.cuda.device_count()}")
    print(f"当前 GPU: {torch.cuda.current_device()}")
    print(f"GPU 名称: {torch.cuda.get_device_name(0)}")
    
    props = torch.cuda.get_device_properties(0)
    print(f"GPU 显存: {props.total_memory / 1024**3:.2f} GB")
    print(f"计算能力: {props.major}.{props.minor}")
    
    print("\n测试 GPU 运算...")
    try:
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()
        z = torch.matmul(x, y)
        print("✓ GPU 运算测试成功！")
    except Exception as e:
        print(f"✗ GPU 运算失败: {e}")
else:
    print("\n⚠ CUDA 不可用，将使用 CPU")

print("\n" + "=" * 60)
