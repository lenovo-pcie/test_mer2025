#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将.npy文件转换为PNG图片格式的脚本 - 修复版本
修复了尺寸计算错误，确保生成合理大小的图像
支持多种帧保存模式：前5帧、每5帧保存一帧、所有帧
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from pathlib import Path

def smart_reshape_1d_to_image(data):
    """
    智能地将1D数据重塑为图像 - 修复版本
    
    Args:
        data: 1D numpy数组
    
    Returns:
        tuple: (重塑后的数据, 宽度, 高度, 是否成功)
    """
    total_elements = data.size
    print(f"   原始数据元素数: {total_elements:,}")
    
    # 方法1：尝试正方形（最优先）
    side_length = int(np.sqrt(total_elements))
    print(f"   尝试正方形: {side_length}x{side_length} = {side_length * side_length:,} 像素")
    
    if side_length * side_length <= total_elements:
        try:
            img_data = data[:side_length * side_length].reshape(side_length, side_length)
            print(f"   ✓ 正方形重塑成功")
            return img_data, side_length, side_length, True
        except Exception as e:
            print(f"   ✗ 正方形重塑失败: {e}")
    
    # 方法2：尝试16:9宽高比
    # 修复：正确的16:9计算
    w_16_9 = int(np.sqrt(total_elements * 16 / 9))
    h_16_9 = int(w_16_9 * 9 / 16)
    actual_pixels_16_9 = w_16_9 * h_16_9
    print(f"   尝试16:9: {w_16_9}x{h_16_9} = {actual_pixels_16_9:,} 像素")
    
    if actual_pixels_16_9 <= total_elements:
        try:
            img_data = data[:actual_pixels_16_9].reshape(h_16_9, w_16_9)
            print(f"   ✓ 16:9重塑成功")
            return img_data, w_16_9, h_16_9, True
        except Exception as e:
            print(f"   ✗ 16:9重塑失败: {e}")
    
    # 方法3：尝试4:3宽高比
    w_4_3 = int(np.sqrt(total_elements * 4 / 3))
    h_4_3 = int(w_4_3 * 3 / 4)
    actual_pixels_4_3 = w_4_3 * h_4_3
    print(f"   尝试4:3: {w_4_3}x{h_4_3} = {actual_pixels_4_3:,} 像素")
    
    if actual_pixels_4_3 <= total_elements:
        try:
            img_data = data[:actual_pixels_4_3].reshape(h_4_3, w_4_3)
            print(f"   ✓ 4:3重塑成功")
            return img_data, w_4_3, h_4_3, True
        except Exception as e:
            print(f"   ✗ 4:3重塑失败: {e}")
    
    # 方法4：基于数学因子的重塑
    print(f"   尝试基于因子的重塑...")
    factors = []
    
    # 找到总元素数的因子对
    for i in range(1, int(np.sqrt(total_elements)) + 1):
        if total_elements % i == 0:
            j = total_elements // i
            if 64 <= i <= 2048 and 64 <= j <= 2048:
                factors.append((i, j))
                factors.append((j, i))
    
    # 按合理性排序（优先选择接近正方形的）
    factors.sort(key=lambda x: abs(x[0] - x[1]))
    
    print(f"   找到 {len(factors)} 个因子对")
    for w, h in factors[:5]:  # 显示前5个
        print(f"     {w}x{h} = {w * h:,} 像素")
    
    for w, h in factors[:3]:  # 只尝试前3个最合理的
        try:
            img_data = data[:w * h].reshape(h, w)
            print(f"   ✓ 因子重塑成功: {w}x{h}")
            return img_data, w, h, True
        except Exception as e:
            print(f"   ✗ 因子重塑失败 {w}x{h}: {e}")
            continue
    
    print(f"   ✗ 所有重塑方法都失败")
    return None, 0, 0, False

def normalize_data(data):
    """
    智能地归一化数据到合适的范围
    
    Args:
        data: numpy数组
    
    Returns:
        numpy数组: 归一化后的数据
    """
    data_min = data.min()
    data_max = data.max()
    
    print(f"   归一化前: 范围 [{data_min:.4f}, {data_max:.4f}], 类型 {data.dtype}")
    
    # 如果数据已经是[0,1]范围，直接返回
    if data_min >= 0 and data_max <= 1:
        print(f"   ✓ 数据已在[0,1]范围内，无需归一化")
        return data
    
    # 如果数据是uint8类型且范围在[0,255]，除以255
    if data.dtype == np.uint8 and data_max > 1:
        normalized = data.astype(np.float32) / 255.0
        print(f"   ✓ uint8数据，除以255归一化")
        return normalized
    
    # 如果数据范围在[0,255]附近，可能是原始像素值，除以255
    if data_max > 100 and data_max <= 255:
        normalized = data.astype(np.float32) / 255.0
        print(f"   ✓ 数据范围在[0,255]，除以255归一化")
        return normalized
    
    # 如果数据范围在[-1,1]附近，进行[-1,1]到[0,1]的映射
    if data_min >= -1 and data_max <= 1:
        if data_min < 0:
            normalized = (data + 1) / 2.0
            print(f"   ✓ 数据范围在[-1,1]，映射到[0,1]")
            return normalized
        else:
            print(f"   ✓ 数据已在[0,1]范围内，无需归一化")
            return data
    
    # 如果数据范围很大，可能是原始像素值，尝试除以255
    if data_max > 100:
        normalized = data.astype(np.float32) / 255.0
        if normalized.max() <= 1.0:
            print(f"   ✓ 数据范围较大，除以255归一化")
            return normalized
    
    # 否则，进行min-max归一化到[0,1]
    if data_max > data_min:
        normalized = (data - data_min) / (data_max - data_min)
        print(f"   ✓ min-max归一化到[0,1]")
        return normalized
    
    print(f"   ⚠ 无法归一化，返回原始数据")
    return data

def convert_npy_to_png(npy_file_path, frame_mode="first5"):
    """
    将.npy文件转换为PNG图片格式
    
    Args:
        npy_file_path: .npy文件路径
        frame_mode: 帧保存模式
            - "first5": 保存前5帧（默认）
            - "every5": 每5帧保存一帧
            - "all": 保存所有帧
    """
    # 检查文件是否存在
    if not os.path.exists(npy_file_path):
        print(f"错误：文件 {npy_file_path} 不存在")
        return
    
    # 设置输出目录和文件名
    output_dir = os.path.dirname(npy_file_path) or "."
    output_filename = Path(npy_file_path).stem
    output_path = os.path.join(output_dir, f"{output_filename}.png")
    
    print(f"输入文件: {npy_file_path}")
    print(f"输出目录: {output_dir}")
    print(f"输出文件名: {output_filename}")
    print(f"帧保存模式: {frame_mode}")
    print("=" * 60)
    
    # 加载.npy文件
    try:
        data = np.load(npy_file_path)
        print(f"成功加载文件: {npy_file_path}")
        print(f"数据形状: {data.shape}")
        print(f"数据类型: {data.dtype}")
        print(f"数据范围: [{data.min():.4f}, {data.max():.4f}]")
        print(f"数据大小: {data.size:,} 个元素")
    except Exception as e:
        print(f"加载.npy文件失败: {e}")
        return
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 根据数据形状和类型选择合适的转换方法
    try:
        if len(data.shape) == 1:
            print(f"检测到1D数据，尝试智能重塑为图像...")
            
            # 尝试重塑为图像
            img_data, width, height, success = smart_reshape_1d_to_image(data)
            
            if success:
                print(f"✓ 成功重塑为图像: {width}x{height}")
                print(f"   重塑后数据形状: {img_data.shape}")
                print(f"   重塑后数据大小: {img_data.size:,} 个元素")
                
                # 验证重塑是否正确
                if img_data.size != width * height:
                    print(f"   ⚠ 警告：重塑后数据大小不匹配！")
                    print(f"      期望: {width * height:,}, 实际: {img_data.size:,}")
                
                # 归一化数据
                img_data = normalize_data(img_data)
                print(f"   归一化后数据范围: [{img_data.min():.4f}, {img_data.max():.4f}]")
                
                # 保存为图像
                plt.figure(figsize=(10, 8))
                plt.imshow(img_data, cmap='gray', aspect='auto')
                plt.axis('off')  # 关闭坐标轴
                plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # 移除所有边距
                
                # 保存高分辨率图像，无边框无白边
                plt.savefig(output_path, dpi=300, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                plt.close()
                
                print(f"✓ 成功重塑并保存为图像: {output_path}")
                print(f"   图像尺寸: {width}x{height}")
                print(f"   数据范围: [{img_data.min():.4f}, {img_data.max():.4f}]")
                
                # 同时保存原始数据的线图作为参考
                line_plot_path = os.path.join(output_dir, f"{Path(npy_file_path).stem}_line_plot.png")
                plt.figure(figsize=(12, 6))
                plt.plot(data[:min(10000, len(data))])  # 只显示前10000个点
                plt.axis('off')  # 关闭坐标轴
                plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # 移除所有边距
                plt.savefig(line_plot_path, dpi=300, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                plt.close()
                print(f"✓ 线图已保存: {line_plot_path}")
                
            else:
                print(f"无法重塑为合理图像，保存为线图...")
                # 保存为线图
                plt.figure(figsize=(12, 6))
                plt.plot(data[:min(10000, len(data))])  # 只显示前10000个点
                plt.axis('off')  # 关闭坐标轴
                plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # 移除所有边距
                plt.savefig(output_path, dpi=300, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                plt.close()
            
        elif len(data.shape) == 2:
            # 2D数据：绘制为热力图
            print(f"检测到2D数据，绘制为热力图...")
            
            # 归一化数据
            data = normalize_data(data)
            
            plt.figure(figsize=(10, 8))
            plt.imshow(data, cmap='viridis', aspect='auto')
            plt.axis('off')  # 关闭坐标轴
            plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # 移除所有边距
            
            # 保存图像，无边框无白边
            plt.savefig(output_path, dpi=300, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
            plt.close()
            
        elif len(data.shape) == 3:
            if data.shape[2] == 3 or data.shape[2] == 4:
                # RGB或RGBA图像数据
                print(f"检测到RGB/RGBA图像数据...")
                
                # 对于RGB数据，需要特殊处理以保持颜色
                print(f"   处理RGB数据，保持原始颜色范围...")
                
                # 检查数据范围，如果是[0,255]范围，转换为[0,1]
                if data.max() > 1.0:
                    print(f"   ✓ RGB数据范围在[0,255]，转换为[0,1]")
                    data = data.astype(np.float32) / 255.0
                elif data.min() < 0:
                    print(f"   ✓ RGB数据范围在[-1,1]，映射到[0,1]")
                    data = (data + 1) / 2.0
                else:
                    print(f"   ✓ RGB数据已在[0,1]范围内")
                
                # 检查并修复RGB通道顺序问题
                print(f"   检查RGB通道顺序...")
                print(f"   原始数据形状: {data.shape}")
                
                # 如果数据范围异常，尝试不同的处理方法
                if data.max() > 1.0 or data.min() < 0:
                    print(f"   ⚠ 数据范围异常，尝试重新处理...")
                    # 重新加载原始数据
                    original_data = np.load(npy_file_path)
                    print(f"   重新加载的原始数据范围: [{original_data.min():.4f}, {original_data.max():.4f}]")
                    
                    # 尝试不同的归一化方法
                    if original_data.max() > 1.0:
                        data = np.clip(original_data, 0, 255).astype(np.float32) / 255.0
                        print(f"   ✓ 使用clip方法处理[0,255]范围")
                    elif original_data.min() < 0:
                        data = np.clip(original_data, -1, 1)
                        data = (data + 1) / 2.0
                        print(f"   ✓ 使用clip方法处理[-1,1]范围")
                    else:
                        data = np.clip(original_data, 0, 1)
                        print(f"   ✓ 使用clip方法处理[0,1]范围")
                
                print(f"   处理后数据范围: [{data.min():.4f}, {data.max():.4f}]")
                
                plt.figure(figsize=(10, 8))
                if data.shape[2] == 4:
                    plt.imshow(data[:, :, :3])  # 只显示RGB通道
                else:
                    # 尝试不同的通道顺序来修复颜色问题
                    print(f"   尝试修复RGB通道顺序...")
                    # 如果颜色偏蓝，可能是BGR顺序，尝试交换R和B通道
                    if data.shape[2] == 3:
                        # 尝试BGR到RGB的转换
                        data_rgb = data.copy()
                        data_rgb[:, :, [0, 2]] = data_rgb[:, :, [2, 0]]  # 交换R和B通道
                        plt.imshow(data_rgb)
                        print(f"   ✓ 尝试BGR到RGB转换")
                    else:
                        plt.imshow(data)
                plt.axis('off')  # 关闭坐标轴
                plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # 移除所有边距
                
                # 保存图像，无边框无白边
                plt.savefig(output_path, dpi=300, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                plt.close()
                
            else:
                # 3D数据：显示第一个切片
                print(f"检测到3D数据，显示第一个切片...")
                
                # 归一化数据
                data = normalize_data(data)
                
                plt.figure(figsize=(10, 8))
                plt.imshow(data[:, :, 0], cmap='viridis')
                plt.axis('off')  # 关闭坐标轴
                plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # 移除所有边距
                
                # 保存图像，无边框无白边
                plt.savefig(output_path, dpi=300, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                plt.close()
                
        elif len(data.shape) == 4:
            # 4D数据：显示所有时间步的RGB图像
            print(f"检测到4D数据，这是一个视频序列！")
            
            # 检查是否是RGB数据
            if data.shape[3] == 3:
                print(f"   数据包含RGB通道，显示完整视频序列")
                print(f"   总帧数: {data.shape[0]}")
                print(f"   图像尺寸: {data.shape[1]}x{data.shape[2]}")
                print(f"   通道数: {data.shape[3]}")
                
                # 对于RGB数据，需要特殊处理以保持颜色
                print(f"   处理RGB数据，保持原始颜色范围...")
                
                # 检查数据范围，如果是[0,255]范围，转换为[0,1]
                if data.max() > 1.0:
                    print(f"   ✓ RGB数据范围在[0,255]，转换为[0,1]")
                    data = data.astype(np.float32) / 255.0
                elif data.min() < 0:
                    print(f"   ✓ RGB数据范围在[-1,1]，映射到[0,1]")
                    data = (data + 1) / 2.0
                else:
                    print(f"   ✓ RGB数据已在[0,1]范围内")
                
                # 检查并修复RGB通道顺序问题
                print(f"   检查RGB通道顺序...")
                print(f"   原始数据形状: {data.shape}")
                
                # 如果数据范围异常，尝试不同的处理方法
                if data.max() > 1.0 or data.min() < 0:
                    print(f"   ⚠ 数据范围异常，尝试重新处理...")
                    # 重新加载原始数据
                    original_data = np.load(npy_file_path)
                    print(f"   重新加载的原始数据范围: [{original_data.min():.4f}, {original_data.max():.4f}]")
                    
                    # 尝试不同的归一化方法
                    if original_data.max() > 1.0:
                        data = np.clip(original_data, 0, 255).astype(np.float32) / 255.0
                        print(f"   ✓ 使用clip方法处理[0,255]范围")
                    elif original_data.min() < 0:
                        data = np.clip(original_data, -1, 1)
                        data = (data + 1) / 2.0
                        print(f"   ✓ 使用clip方法处理[-1,1]范围")
                    else:
                        data = np.clip(original_data, 0, 1)
                        print(f"   ✓ 使用clip方法处理[0,1]范围")
                
                print(f"   处理后数据范围: [{data.min():.4f}, {data.max():.4f}]")
                
                # 创建视频帧网格显示
                num_frames = data.shape[0]
                grid_size = int(np.ceil(np.sqrt(num_frames)))
                
                print(f"   创建 {grid_size}x{grid_size} 网格显示所有 {num_frames} 帧...")
                
                # 创建大图显示所有帧 - 优化内存使用
                print(f"   正在创建网格图，这可能需要一些时间...")
                
                # 根据帧数动态调整图像大小，避免内存问题
                if num_frames <= 16:
                    figsize = (16, 16)
                    dpi = 150
                elif num_frames <= 36:
                    figsize = (20, 20)
                    dpi = 120
                else:
                    figsize = (24, 24)
                    dpi = 100
                
                print(f"   使用图像尺寸: {figsize}, DPI: {dpi}")
                
                try:
                    fig, axes = plt.subplots(grid_size, grid_size, figsize=figsize, dpi=dpi)
                    fig.suptitle(f'Video Sequence: {Path(npy_file_path).name}\nAll {num_frames} Frames ({data.shape[1]}x{data.shape[2]} RGB)', fontsize=12)
                    
                    # 如果grid_size=1，axes不是数组
                    if grid_size == 1:
                        axes = [axes]
                    elif grid_size > 1:
                        axes = axes.flatten()
                    
                    # 显示每一帧，添加进度提示
                    print(f"   正在处理 {num_frames} 帧...")
                    for i in range(grid_size * grid_size):
                        if i < num_frames:
                            # 显示RGB帧，尝试修复通道顺序
                            if data.shape[3] == 3:
                                # 尝试BGR到RGB的转换
                                frame_data = data[i, :, :, :].copy()
                                frame_data[:, :, [0, 2]] = frame_data[:, :, [2, 0]]  # 交换R和B通道
                                axes[i].imshow(frame_data)
                            else:
                                axes[i].imshow(data[i, :, :, :])
                            axes[i].set_title(f'Frame {i}', fontsize=8)
                            axes[i].axis('off')
                            
                            # 每10帧显示一次进度
                            if (i + 1) % 10 == 0:
                                print(f"     已处理 {i + 1}/{num_frames} 帧")
                        else:
                            # 隐藏多余的子图
                            axes[i].axis('off')
                    
                    print(f"   正在保存网格图...")
                    plt.tight_layout()
                    
                    # 保存所有帧的网格图
                    grid_output_path = os.path.join(output_dir, f"{Path(npy_file_path).stem}_all_frames_grid.png")
                    plt.savefig(grid_output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
                    plt.close()
                    print(f"✓ 所有帧网格图已保存: {grid_output_path}")
                    
                except Exception as e:
                    print(f"   ⚠ 创建网格图失败: {e}")
                    print(f"   跳过网格图创建，继续处理单独帧...")
                    # 如果网格图创建失败，继续处理单独帧
                
                # 同时保存帧作为单独文件（纯图像，无标题无边框）
                print(f"   正在根据模式 '{frame_mode}' 保存帧...")
                
                if frame_mode == "first5":
                    # 保存前5帧
                    frames_to_save = min(5, num_frames)
                    frame_indices = list(range(frames_to_save))
                    print(f"   保存前 {frames_to_save} 帧")
                elif frame_mode == "every5":
                    # 每5帧保存一帧
                    frame_indices = list(range(0, num_frames, 5))
                    frames_to_save = len(frame_indices)
                    print(f"   每5帧保存一帧，共保存 {frames_to_save} 帧")
                elif frame_mode == "all":
                    # 保存所有帧
                    frame_indices = list(range(num_frames))
                    frames_to_save = num_frames
                    print(f"   保存所有 {frames_to_save} 帧")
                else:
                    # 默认保存前5帧
                    frames_to_save = min(5, num_frames)
                    frame_indices = list(range(frames_to_save))
                    print(f"   未知模式，默认保存前 {frames_to_save} 帧")
                
                print(f"   帧索引: {frame_indices}")
                
                for i, frame_idx in enumerate(frame_indices):
                    frame_output_path = os.path.join(output_dir, f"{output_filename}_frame{frame_idx:02d}.png")
                    
                    try:
                        # 创建纯图像，无标题无边框
                        plt.figure(figsize=(8, 8), dpi=100)  # 降低DPI以节省内存
                        # 尝试修复通道顺序
                        if data.shape[3] == 3:
                            frame_data = data[frame_idx, :, :, :].copy()
                            frame_data[:, :, [0, 2]] = frame_data[:, :, [2, 0]]  # 交换R和B通道
                            plt.imshow(frame_data)
                        else:
                            plt.imshow(data[frame_idx, :, :, :])
                        plt.axis('off')  # 关闭坐标轴
                        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # 移除所有边距
                        
                        # 保存图像，无边框无白边
                        plt.savefig(frame_output_path, dpi=100, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                        plt.close()
                        print(f"✓ 第{frame_idx}帧已保存: {frame_output_path}")
                        
                    except Exception as e:
                        print(f"   ⚠ 保存第{frame_idx}帧失败: {e}")
                        continue
                
                # 显示第一帧作为主输出（纯图像，无标题无边框）
                try:
                    plt.figure(figsize=(12, 10), dpi=100)  # 降低DPI以节省内存
                    # 尝试修复通道顺序
                    if data.shape[3] == 3:
                        frame_data = data[0, :, :, :].copy()
                        frame_data[:, :, [0, 2]] = frame_data[:, :, [2, 0]]  # 交换R和B通道
                        plt.imshow(frame_data)
                    else:
                        plt.imshow(data[0, :, :, :])
                    plt.axis('off')  # 关闭坐标轴
                    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # 移除所有边距
                    
                    # 保存主输出图像，无边框无白边
                    plt.savefig(output_path, dpi=100, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                    plt.close()
                    print(f"✓ 主输出图像已保存: {output_path}")
                    
                except Exception as e:
                    print(f"   ⚠ 保存主输出图像失败: {e}")
                    # 如果保存失败，尝试使用更低的DPI
                    try:
                        plt.figure(figsize=(8, 8), dpi=72)
                        if data.shape[3] == 3:
                            frame_data = data[0, :, :, :].copy()
                            frame_data[:, :, [0, 2]] = frame_data[:, :, [2, 0]]
                            plt.imshow(frame_data)
                        else:
                            plt.imshow(data[0, :, :, :])
                        plt.axis('off')
                        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
                        plt.savefig(output_path, dpi=72, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                        plt.close()
                        print(f"✓ 主输出图像已保存（低DPI）: {output_path}")
                    except Exception as e2:
                        print(f"   ❌ 保存主输出图像完全失败: {e2}")
                
            else:
                print(f"   数据不是RGB格式，显示第一个时间步的第一个切片...")
                
                # 归一化数据
                data = normalize_data(data)
                
                plt.figure(figsize=(10, 8))
                plt.imshow(data[0, :, :, 0], cmap='viridis')
                plt.axis('off')  # 关闭坐标轴
                plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # 移除所有边距
                
                # 保存图像，无边框无白边
                plt.savefig(output_path, dpi=300, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                plt.close()
                
        else:
            # 高维数据：显示第一个元素
            print(f"检测到高维数据，显示前1000个元素...")
            
            # 归一化数据
            data = normalize_data(data)
            
            plt.figure(figsize=(12, 6))
            first_element = data.reshape(-1)[:1000]  # 取前1000个元素
            plt.plot(first_element)
            plt.axis('off')  # 关闭坐标轴
            plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # 移除所有边距
            
            # 保存图像，无边框无白边
            plt.savefig(output_path, dpi=300, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
            plt.close()
        
        print(f"✓ 成功转换并保存: {output_path}")
        
    except Exception as e:
        print(f"转换失败: {e}")
        import traceback
        traceback.print_exc()
        return

def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(
        description="将.npy文件转换为PNG图片格式，支持多种帧保存模式",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python convert_npy_png_fixed.py                                    # 使用默认文件，保存前5帧
  python convert_npy_png_fixed.py sample.npy                         # 转换指定文件，保存前5帧
  python convert_npy_png_fixed.py sample.npy --mode first5           # 保存前5帧（默认）
  python convert_npy_png_fixed.py sample.npy --mode every5            # 每5帧保存一帧
  python convert_npy_png_fixed.py sample.npy --mode all              # 保存所有帧
        """
    )
    
    parser.add_argument(
        'input_file', 
        nargs='?', 
        default="sample_00001227.npy",
        help='输入的.npy文件路径 (默认: sample_00001227.npy)'
    )
    
    parser.add_argument(
        '--mode', 
        choices=['first5', 'every5', 'all'],
        default='first5',
        help='帧保存模式: first5(前5帧), every5(每5帧), all(所有帧) (默认: first5)'
    )
    
    args = parser.parse_args()
    
    # 检查输入文件是否存在
    if not os.path.exists(args.input_file):
        print(f"❌ 文件 {args.input_file} 不存在")
        print("请提供有效的.npy文件路径")
        return
    
    print(f"🚀 开始转换文件: {args.input_file}")
    print(f"📹 帧保存模式: {args.mode}")
    print("=" * 60)
    
    # 转换文件
    convert_npy_to_png(args.input_file, args.mode)
    
    print("\n" + "=" * 60)
    print("✨ 转换完成！")

if __name__ == "__main__":
    main() 