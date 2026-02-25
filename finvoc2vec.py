"""
批量处理音频文件的示例脚本
使用前请修改下面的路径配置
"""
import os
import glob
import subprocess
import torch

def main():
    # ========== 配置区域 ==========
    # 模型目录（包含预训练模型的文件夹）
    model_dir = "./finvoc2vec_pretrained"
    
    # 音频文件目录（包含 mp3 文件的文件夹）
    audio_dir = r"J:\工程\SSSE——SPIDER\Friendly-Downloader\roadshow_downloads\audio"
    
    # 输出目录（生成的 npy 文件保存位置）
    out_dir = "./output"
    
    # 可选：Excel 文件路径（如果需要写入情感结果）
    xlsx_file = "./output_Vocaltone.xlsx"  # 例如: "./results.xlsx"
    # ========== 配置区域结束 ==========

    # 检测 GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print()

    # 查找所有 mp3 文件
    mp3_files = sorted(glob.glob(os.path.join(audio_dir, "*.mp3")))
    
    if not mp3_files:
        print(f"错误: 在 {audio_dir} 中没有找到 mp3 文件")
        print(f"请检查路径是否正确")
        return

    print(f"找到 {len(mp3_files)} 个音频文件")
    print()

    # 处理每个文件
    for i, mp3_path in enumerate(mp3_files, 1):
        print(f"[{i}/{len(mp3_files)}] 处理: {os.path.basename(mp3_path)}")
        
        cmd = [
            "python",
            "finvoc2vec_mp3.py",
            "--model_dir", model_dir,
            "--input", mp3_path,
            "--out_dir", out_dir,
            "--device", device,
            "--use_logits",
        ]
        
        # 如果指定了 Excel 文件
        if xlsx_file:
            cmd.extend(["--xlsx", xlsx_file])
        
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"错误: 处理 {mp3_path} 失败")
            print(f"错误信息: {e}")
            continue
    
    print()
    print("=" * 60)
    print("批量处理完成！")
    print(f"结果保存在: {os.path.abspath(out_dir)}")
    print("=" * 60)


if __name__ == "__main__":
    main()


