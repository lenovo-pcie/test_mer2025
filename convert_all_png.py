#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量转换脚本：将track1_data下所有子目录中的.npy文件转换为PNG图片
提取图片帧并保存到track1_data_process下对应的子目录
支持多种帧保存模式：前5帧、每5帧保存一帧、所有帧
支持网格图生成控制
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import shutil
import argparse

def smart_reshape_1d_to_image(data):
    """
    智能地将1D数据重塑为图像 - 从convert_npy_png_fixed.py复制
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
    
    for i in range(1, int(np.sqrt(total_elements)) + 1):
        if total_elements % i == 0:
            j = total_elements // i
            if 64 <= i <= 2048 and 64 <= j <= 2048:
                factors.append((i, j))
                factors.append((j, i))
    
    factors.sort(key=lambda x: abs(x[0] - x[1]))
    
    print(f"   找到 {len(factors)} 个因子对")
    for w, h in factors[:5]:
        print(f"     {w}x{h} = {w * h:,} 像素")
    
    for w, h in factors[:3]:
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
    智能地归一化数据到合适的范围 - 从convert_npy_png_fixed.py复制
    """
    data_min = data.min()
    data_max = data.max()
    
    print(f"   归一化前: 范围 [{data_min:.4f}, {data_max:.4f}], 类型 {data.dtype}")
    
    if data_min >= 0 and data_max <= 1:
        print(f"   ✓ 数据已在[0,1]范围内，无需归一化")
        return data
    
    if data.dtype == np.uint8 and data_max > 1:
        normalized = data.astype(np.float32) / 255.0
        print(f"   ✓ uint8数据，除以255归一化")
        return normalized
    
    if data_max > 100:
        normalized = data.astype(np.float32) / 255.0
        if normalized.max() <= 1.0:
            print(f"   ✓ 数据范围较大，除以255归一化")
            return normalized
    
    if data_max > data_min:
        normalized = (data - data_min) / (data_max - data_min)
        print(f"   ✓ min-max归一化到[0,1]")
        return normalized
    
    print(f"   ⚠ 无法归一化，返回原始数据")
    return data

def convert_npy_to_png(npy_file_path, output_dir, max_frames=None, generate_grid=True, frame_mode="first5"):
    """
    将.npy文件转换为PNG图片 - 从convert_npy_png_fixed.py复制并修改
    
    Args:
        npy_file_path: .npy文件路径
        output_dir: 输出目录
        max_frames: 最大保存帧数，None表示保存所有帧
        generate_grid: 是否生成网格图，True表示生成，False表示不生成
        frame_mode: 帧保存模式
            - "first5": 保存前5帧（默认）
            - "every5": 每5帧保存一帧
            - "all": 保存所有帧
    """
    if not os.path.exists(npy_file_path):
        print(f"错误：文件 {npy_file_path} 不存在")
        return False
    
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
        return False
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 根据数据形状和类型选择合适的转换方法
    try:
        if len(data.shape) == 1:
            print(f"检测到1D数据，尝试智能重塑为图像...")
            
            img_data, width, height, success = smart_reshape_1d_to_image(data)
            
            if success:
                print(f"✓ 成功重塑为图像: {width}x{height}")
                
                img_data = normalize_data(img_data)
                
                # 保存为图像 - 保持原始尺寸
                # 计算精确的figsize以保持原始像素尺寸
                original_height, original_width = img_data.shape
                # 使用固定的DPI，计算对应的figsize
                target_dpi = 100
                figsize_width = original_width / target_dpi
                figsize_height = original_height / target_dpi
                
                plt.figure(figsize=(figsize_width, figsize_height))
                plt.imshow(img_data, cmap='gray', aspect='auto')
                plt.axis('off')
                plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
                
                output_path = os.path.join(output_dir, f"{Path(npy_file_path).stem}.png")
                # 使用精确的DPI和figsize确保输出尺寸
                plt.savefig(output_path, dpi=target_dpi, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                plt.close()
                
                print(f"✓ 成功重塑并保存为图像: {output_path}")
                print(f"   原始数据尺寸: {original_width}x{original_height}")
                print(f"   使用的figsize: {figsize_width:.2f}x{figsize_height:.2f} 英寸")
                print(f"   输出DPI: {target_dpi}")
                print(f"   预期输出尺寸: {original_width}x{original_height}")
                
            else:
                print(f"无法重塑为合理图像，保存为线图...")
                plt.figure(figsize=(12, 6))
                plt.plot(data[:min(10000, len(data))])
                plt.axis('off')
                plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
                
                output_path = os.path.join(output_dir, f"{Path(npy_file_path).stem}.png")
                plt.savefig(output_path, dpi=300, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                plt.close()
            
        elif len(data.shape) == 2:
            print(f"检测到2D数据，绘制为热力图...")
            
            data = normalize_data(data)
            
            # 计算精确的figsize以保持原始像素尺寸
            original_height, original_width = data.shape
            target_dpi = 100
            figsize_width = original_width / target_dpi
            figsize_height = original_height / target_dpi
            
            plt.figure(figsize=(figsize_width, figsize_height))
            plt.imshow(data, cmap='viridis', aspect='auto')
            plt.axis('off')
            plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
            
            output_path = os.path.join(output_dir, f"{Path(npy_file_path).stem}.png")
            plt.savefig(output_path, dpi=target_dpi, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
            plt.close()
            
            print(f"✓ 成功保存2D热力图: {output_path}")
            print(f"   原始数据尺寸: {original_width}x{original_height}")
            print(f"   使用的figsize: {figsize_width:.2f}x{figsize_height:.2f} 英寸")
            print(f"   预期输出尺寸: {original_width}x{original_height}")
            
        elif len(data.shape) == 3:
            if data.shape[2] == 3 or data.shape[2] == 4:
                print(f"检测到RGB/RGBA图像数据...")
                
                data = normalize_data(data)
                
                # 计算精确的figsize以保持原始像素尺寸
                original_height, original_width = data.shape[:2]
                target_dpi = 100
                figsize_width = original_width / target_dpi
                figsize_height = original_height / target_dpi
                
                plt.figure(figsize=(figsize_width, figsize_height))
                if data.shape[2] == 4:
                    plt.imshow(data[:, :, :3])
                else:
                    plt.imshow(data)
                plt.axis('off')
                plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
                
                output_path = os.path.join(output_dir, f"{Path(npy_file_path).stem}.png")
                plt.savefig(output_path, dpi=target_dpi, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                plt.close()
                
                print(f"✓ 成功保存RGB/RGBA图像: {output_path}")
                print(f"   原始数据尺寸: {original_width}x{original_height}")
                print(f"   使用的figsize: {figsize_width:.2f}x{figsize_height:.2f} 英寸")
                print(f"   预期输出尺寸: {original_width}x{original_height}")
                
            else:
                print(f"检测到3D数据，显示第一个切片...")
                
                data = normalize_data(data)
                
                # 计算精确的figsize以保持原始像素尺寸
                original_height, original_width = data.shape[:2]
                target_dpi = 100
                figsize_width = original_width / target_dpi
                figsize_height = original_height / target_dpi
                
                plt.figure(figsize=(figsize_width, figsize_height))
                plt.imshow(data[:, :, 0], cmap='viridis')
                plt.axis('off')
                plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
                
                output_path = os.path.join(output_dir, f"{Path(npy_file_path).stem}.png")
                plt.savefig(output_path, dpi=target_dpi, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                plt.close()
                
                print(f"✓ 成功保存3D数据切片: {output_path}")
                print(f"   原始数据尺寸: {original_width}x{original_height}")
                print(f"   使用的figsize: {figsize_width:.2f}x{figsize_height:.2f} 英寸")
                print(f"   预期输出尺寸: {original_width}x{original_height}")
                
        elif len(data.shape) == 4:
            print(f"检测到4D数据，这是一个视频序列！")
            
            if data.shape[3] == 3:
                print(f"   数据包含RGB通道，显示完整视频序列")
                print(f"   总帧数: {data.shape[0]}")
                print(f"   图像尺寸: {data.shape[1]}x{data.shape[2]}")
                print(f"   通道数: {data.shape[3]}")
                
                data = normalize_data(data)
                
                # 计算总帧数（在网格与逐帧保存之外统一可用）
                num_frames = data.shape[0]
                
                # 根据用户选择决定是否生成网格图
                if generate_grid:
                    # 创建视频帧网格显示
                    grid_size = int(np.ceil(np.sqrt(num_frames)))
                    
                    print(f"   创建 {grid_size}x{grid_size} 网格显示所有 {num_frames} 帧...")
                    
                    # 创建大图显示所有帧
                    fig, axes = plt.subplots(grid_size, grid_size, figsize=(20, 20))
                    fig.suptitle(f'Video Sequence: {Path(npy_file_path).name}\nAll {num_frames} Frames ({data.shape[1]}x{data.shape[2]} RGB)', fontsize=16)
                    
                    if grid_size == 1:
                        axes = [axes]
                    elif grid_size > 1:
                        axes = axes.flatten()
                    
                    # 显示每一帧
                    for i in range(grid_size * grid_size):
                        if i < num_frames:
                            axes[i].imshow(data[i, :, :, :])
                            axes[i].set_title(f'Frame {i}', fontsize=10)
                            axes[i].axis('off')
                        else:
                            axes[i].axis('off')
                    
                    plt.tight_layout()
                    
                    # 保存所有帧的网格图
                    grid_output_path = os.path.join(output_dir, f"{Path(npy_file_path).stem}_all_frames_grid.png")
                    plt.savefig(grid_output_path, dpi=300, bbox_inches='tight', facecolor='white')
                    plt.close()
                    print(f"✓ 所有帧网格图已保存: {grid_output_path}")
                else:
                    print(f"   跳过网格图生成（用户选择）")
                
                # 保存帧作为单独文件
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
                
                # 应用最大帧数限制（如果指定了max_frames参数）
                if max_frames is not None and max_frames > 0:
                    if frames_to_save > max_frames:
                        print(f"   📊 应用最大帧数限制: {max_frames} 帧")
                        frame_indices = frame_indices[:max_frames]
                        frames_to_save = len(frame_indices)
                        print(f"   📊 限制后实际保存帧数: {frames_to_save} 帧")
                
                print(f"   帧索引: {frame_indices}")
                
                for i, frame_idx in enumerate(frame_indices):
                    frame_output_path = os.path.join(output_dir, f"{Path(npy_file_path).stem}_frame{frame_idx:02d}.png")
                    
                    # 计算精确的figsize以保持原始像素尺寸
                    original_height, original_width = data.shape[1:3]
                    target_dpi = 100
                    figsize_width = original_width / target_dpi
                    figsize_height = original_height / target_dpi
                    
                    plt.figure(figsize=(figsize_width, figsize_height))
                    plt.imshow(data[frame_idx, :, :, :])
                    plt.axis('off')
                    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
                    
                    plt.savefig(frame_output_path, dpi=target_dpi, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                    plt.close()
                    
                    # 每10帧显示一次进度
                    if (i + 1) % 10 == 0 or i == frames_to_save - 1:
                        print(f"   ✓ 已保存 {i + 1}/{frames_to_save} 帧 (第{frame_idx}帧)")
                        print(f"      📊 帧尺寸: {original_width}x{original_height}, figsize: {figsize_width:.2f}x{figsize_height:.2f}")
                        print(f"      📊 预期输出尺寸: {original_width}x{original_height}")
                
                if frame_mode == "every5" and frames_to_save < num_frames:
                    print(f"   ⚠ 每5帧模式，共保存了 {frames_to_save} 帧，总帧数: {num_frames}")
                elif frame_mode == "first5" and frames_to_save < num_frames:
                    print(f"   ⚠ 前5帧模式，共保存了 {frames_to_save} 帧，总帧数: {num_frames}")
                else:
                    print(f"   ✓ 所有 {frames_to_save} 帧已保存完成")
                
                # 显示第一帧作为主输出 - 保持原始尺寸
                original_height, original_width = data.shape[1:3]
                target_dpi = 100
                figsize_width = original_width / target_dpi
                figsize_height = original_height / target_dpi
                
                plt.figure(figsize=(figsize_width, figsize_height))
                plt.imshow(data[0, :, :, :])
                plt.axis('off')
                plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
                
                output_path = os.path.join(output_dir, f"{Path(npy_file_path).stem}.png")
                plt.savefig(output_path, dpi=target_dpi, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                plt.close()
                
                print(f"✓ 主输出图像已保存: {output_path}")
                print(f"   原始数据尺寸: {original_width}x{original_height}")
                print(f"   使用的figsize: {figsize_width:.2f}x{figsize_height:.2f} 英寸")
                print(f"   预期输出尺寸: {original_width}x{original_height}")
                
            else:
                print(f"   数据不是RGB格式，显示第一个时间步的第一个切片...")
                
                data = normalize_data(data)
                
                # 计算精确的figsize以保持原始像素尺寸
                original_height, original_width = data.shape[1:3]
                target_dpi = 100
                figsize_width = original_width / target_dpi
                figsize_height = original_height / target_dpi
                
                plt.figure(figsize=(figsize_width, figsize_height))
                plt.imshow(data[0, :, :, 0], cmap='viridis')
                plt.axis('off')
                plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
                
                output_path = os.path.join(output_dir, f"{Path(npy_file_path).stem}.png")
                plt.savefig(output_path, dpi=target_dpi, bbox_inches=None, pad_inches=0, facecolor='none', edgecolor='none')
                plt.close()
                
                print(f"✓ 非RGB格式数据已保存: {output_path}")
                print(f"   原始数据尺寸: {original_width}x{original_height}")
                print(f"   使用的figsize: {figsize_width:.2f}x{figsize_height:.2f} 英寸")
                print(f"   预期输出尺寸: {original_width}x{original_height}")
                
        else:
            print(f"检测到高维数据，显示前1000个元素...")
            
            data = normalize_data(data)
            
            # 对于高维数据，使用适中的figsize
            plt.figure(figsize=(8, 6))
            first_element = data.reshape(-1)[:1000]
            plt.plot(first_element)
            plt.axis('off')
            plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
            
            output_path = os.path.join(output_dir, f"{Path(npy_file_path).stem}.png")
            plt.savefig(output_path, dpi=100, bbox_inches='tight', pad_inches=0, facecolor='none', edgecolor='none')
            plt.close()
            
            print(f"✓ 高维数据已保存: {output_path}")
            print(f"   显示前1000个元素，使用figsize: 8x6 英寸")
        
        print(f"✓ 成功转换并保存: {output_path}")
        return True
        
    except Exception as e:
        print(f"转换失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def process_all_npy_files(max_frames=None, generate_grid=True, frame_mode="first5"):
    """
    处理track1_data下所有子目录中的.npy文件
    
    Args:
        max_frames: 最大保存帧数，None表示保存所有帧
        generate_grid: 是否生成网格图，True表示生成，False表示不生成
        frame_mode: 帧保存模式
            - "first5": 保存前5帧（默认）
            - "every5": 每5帧保存一帧
            - "all": 保存所有帧
    """
    track1_data_dir = os.path.join("..", "track1_data")
    output_base_dir = os.path.join("..", "track1_data_process")
    
    # 检查源目录是否存在
    if not os.path.exists(track1_data_dir):
        print(f"❌ 源目录 {track1_data_dir} 不存在")
        return
    
    # 创建输出根目录
    os.makedirs(output_base_dir, exist_ok=True)
    print(f"✓ 输出根目录已创建: {output_base_dir}")
    
    # 统计信息
    total_npy_files = 0
    successful_conversions = 0
    failed_conversions = 0
    
    # 遍历track1_data下的所有子目录
    for root, dirs, files in os.walk(track1_data_dir):
        # 跳过根目录
        if root == track1_data_dir:
            continue
        
        # 计算相对路径
        rel_path = os.path.relpath(root, track1_data_dir)
        output_dir = os.path.join(output_base_dir, rel_path)
        
        print(f"\n📁 处理目录: {rel_path}")
        print(f"   输出目录: {output_dir}")
        
        # 创建对应的输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 查找.npy文件
        npy_files = [f for f in files if f.endswith('.npy')]
        
        if not npy_files:
            print(f"   ⚠ 该目录下没有.npy文件")
            continue
        
        print(f"   找到 {len(npy_files)} 个.npy文件")
        
        # 处理每个.npy文件
        for npy_file in npy_files:
            npy_path = os.path.join(root, npy_file)
            total_npy_files += 1
            
            print(f"\n   🔄 处理文件: {npy_file}")
            print(f"      完整路径: {npy_path}")
            
            try:
                # 转换.npy文件为PNG
                success = convert_npy_to_png(npy_path, output_dir, max_frames, generate_grid, frame_mode)
                
                if success:
                    successful_conversions += 1
                    print(f"      ✅ 转换成功")
                else:
                    failed_conversions += 1
                    print(f"      ❌ 转换失败")
                    
            except Exception as e:
                failed_conversions += 1
                print(f"      ❌ 处理异常: {e}")
                continue
    
    # 输出统计信息
    print(f"\n🎉 批量转换完成！")
    print(f"   总.npy文件数: {total_npy_files}")
    print(f"   成功转换: {successful_conversions}")
    print(f"   转换失败: {failed_conversions}")
    print(f"   成功率: {successful_conversions/total_npy_files*100:.1f}%" if total_npy_files > 0 else "   成功率: 0%")
    print(f"\n   输出目录: {output_base_dir}")
    print(f"   所有PNG图片已保存到对应的子目录中")

def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(
        description="批量转换track1_data下的所有.npy文件为PNG图片",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python convert_all_png.py                                    # 保存前5帧，生成网格图
  python convert_all_png.py -f 10                             # 每个视频最多保存10帧
  python convert_all_png.py --frames 5                        # 每个视频最多保存5帧
  python convert_all_png.py -f 0                              # 不保存单独帧，只保存网格图
  python convert_all_png.py --grid                            # 生成网格图
  python convert_all_png.py --no-grid                         # 不生成网格图
  python convert_all_png.py --mode first5                     # 保存前5帧（默认）
  python convert_all_png.py --mode every5                     # 每5帧保存一帧
  python convert_all_png.py --mode all                        # 保存所有帧
  python convert_all_png.py --mode every5 --no-grid           # 每5帧保存一帧，不生成网格图
  python convert_all_png.py --mode every5 --no-grid --frames 5  
        """
    )
    
    # 默认启用网格图
    parser.set_defaults(grid=True)
    
    parser.add_argument(
        '-f', '--frames', 
        type=int, 
        default=None,
        help='每个视频最多保存的帧数 (默认: 保存所有帧)'
    )
    
    parser.add_argument(
        '--grid',
        action='store_true',
        help='生成视频序列的网格图 (默认: 生成)'
    )
    
    parser.add_argument(
        '--no-grid',
        action='store_false',
        dest='grid',
        help='不生成视频序列的网格图'
    )
    
    parser.add_argument(
        '--mode', 
        choices=['first5', 'every5', 'all'],
        default='first5',
        help='帧保存模式: first5(前5帧), every5(每5帧), all(所有帧) (默认: first5)'
    )
    
    args = parser.parse_args()
    
    # 显示参数信息
    if args.frames is None:
        print("🚀 开始批量转换track1_data下的所有.npy文件...")
        print("📹 帧数设置: 保存所有帧")
    elif args.frames == 0:
        print("🚀 开始批量转换track1_data下的所有.npy文件...")
        print("📹 帧数设置: 不保存单独帧，只保存网格图")
    else:
        print("🚀 开始批量转换track1_data下的所有.npy文件...")
        print(f"📹 帧数设置: 每个视频最多保存 {args.frames} 帧")
    
    if args.grid:
        print("🖼️  网格图设置: 生成视频序列网格图")
    else:
        print("🖼️  网格图设置: 不生成视频序列网格图")
    
    print(f"🎬 帧保存模式: {args.mode}")
    print("=" * 60)
    
    # 检查track1_data目录
    if not os.path.exists("track1_data"):
        print("❌ track1_data目录不存在")
        print("请确保当前目录下有track1_data目录")
        return
    
    # 开始处理
    process_all_npy_files(args.frames, args.grid, args.mode)
    
    print("\n" + "=" * 60)
    print("✨ 批量转换脚本执行完成！")

if __name__ == "__main__":
    main() 