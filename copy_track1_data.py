#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
复制track1数据文件的脚本
读取track1_train_disdim.csv文件，将指定的目录从源目录复制到目标目录
第一列是目录路径名，用于构建完整的源目录和目标目录路径
会复制整个目录及其所有内容
"""

import csv
import os
import shutil
from pathlib import Path

def copy_track1_data():
    # 源目录和目标目录
    source_dir = "/mnt/public/share/data/MER2025/mer2025-dataset/openface_face"
    target_dir = "/mnt/public/guojun/MER25/track1_data"
    csv_file = "/mnt/public/guojun/MER25/track1_train_disdim.csv"
    
    # 检查源目录是否存在
    if not os.path.exists(source_dir):
        print(f"错误：源目录 {source_dir} 不存在")
        return
    
    # 创建目标目录（如果不存在）
    os.makedirs(target_dir, exist_ok=True)
    print(f"目标目录: {target_dir}")
    
    # 统计变量
    total_files = 0
    copied_files = 0
    missing_files = 0
    error_files = 0
    
    try:
        with open(csv_file, 'r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            
            for row in reader:
                total_files += 1
                filepath = row['name']  # 第一列是路径名
                
                # 构建源文件路径和目标文件路径
                source_file = os.path.join(source_dir, filepath)
                target_file = os.path.join(target_dir, filepath)
                
                # 检查源目录是否存在
                if os.path.exists(source_file):
                    try:
                        # 确保目标目录存在
                        os.makedirs(os.path.dirname(target_file), exist_ok=True)
                        
                        # 复制整个目录及其内容
                        if os.path.isdir(source_file):
                            # 如果目标目录已存在，先删除
                            if os.path.exists(target_file):
                                shutil.rmtree(target_file)
                            
                            # 复制整个目录
                            shutil.copytree(source_file, target_file)
                            copied_files += 1
                            print(f"已复制目录: {filepath}")
                        else:
                            # 如果是文件，直接复制
                            shutil.copy2(source_file, target_file)
                            copied_files += 1
                            print(f"已复制文件: {filepath}")
                            
                    except Exception as e:
                        error_files += 1
                        print(f"复制失败 {filepath}: {e}")
                else:
                    missing_files += 1
                    print(f"目录/文件不存在: {filepath}")
                
                # 每100个文件显示一次进度
                if total_files % 100 == 0:
                    print(f"进度: 已处理 {total_files} 个文件...")
    
    except FileNotFoundError:
        print(f"错误：找不到CSV文件 {csv_file}")
        return
    except Exception as e:
        print(f"读取CSV文件时出错: {e}")
        return
    
    # 打印最终统计信息
    print("\n" + "="*50)
    print("复制完成！统计信息：")
    print(f"总文件数: {total_files}")
    print(f"成功复制: {copied_files}")
    print(f"文件缺失: {missing_files}")
    print(f"复制失败: {error_files}")
    print("="*50)

if __name__ == "__main__":
    print("开始复制track1数据文件...")
    copy_track1_data() 