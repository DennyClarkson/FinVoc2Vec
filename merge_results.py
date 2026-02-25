"""
合并所有 CSV 结果文件为一个总表
"""
import os
import glob
import pandas as pd

def merge_results(output_dir="./output", output_file="results_summary.csv"):
    """合并所有 CSV 结果文件"""
    
    # 查找所有 CSV 文件
    csv_files = glob.glob(os.path.join(output_dir, "*.csv"))
    
    if not csv_files:
        print(f"在 {output_dir} 中没有找到 CSV 文件")
        return
    
    print(f"找到 {len(csv_files)} 个结果文件")
    
    # 读取并合并所有 CSV
    dfs = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file, encoding='utf-8-sig')
            dfs.append(df)
        except Exception as e:
            print(f"读取 {csv_file} 失败: {e}")
    
    if not dfs:
        print("没有成功读取任何文件")
        return
    
    # 合并所有数据
    merged_df = pd.concat(dfs, ignore_index=True)
    
    # 按文件名排序
    merged_df = merged_df.sort_values('文件名')
    
    # 保存合并结果
    output_path = os.path.join(output_dir, output_file)
    merged_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    print(f"\n合并完成！")
    print(f"总共 {len(merged_df)} 条记录")
    print(f"保存到: {output_path}")
    
    # 显示统计信息
    print("\n情感分布:")
    print(merged_df['预测'].value_counts())
    
    return merged_df

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="合并所有 CSV 结果文件")
    parser.add_argument(
        "--output_dir",
        default="./output",
        help="结果目录（默认: ./output）",
    )
    parser.add_argument(
        "--output_file",
        default="results_summary.csv",
        help="输出文件名（默认: results_summary.csv）",
    )
    
    args = parser.parse_args()
    merge_results(args.output_dir, args.output_file)

