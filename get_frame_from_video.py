#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从track1_video目录下的mp4文件中提取视频帧
每5帧提取一帧，最多提取6帧
保存到track1_video_process对应的文件名目录中
"""

import cv2
import os
import glob
from pathlib import Path
import argparse

def extract_frames_from_video(video_path, output_dir, frame_interval=5, max_frames=6):
    """
    从视频文件中提取帧
    
    Args:
        video_path: 视频文件路径
        output_dir: 输出目录
        frame_interval: 帧间隔（每几帧提取一帧）
        max_frames: 最大提取帧数
    """
    try:
        # 打开视频文件
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ 无法打开视频文件: {video_path}")
            return False
        
        # 获取视频信息
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        
        print(f"📹 视频信息: {Path(video_path).name}")
        print(f"   总帧数: {total_frames}")
        print(f"   帧率: {fps:.2f} fps")
        print(f"   时长: {duration:.2f} 秒")
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 提取帧
        frame_count = 0
        extracted_count = 0
        frame_indices = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 每frame_interval帧提取一帧
            if frame_count % frame_interval == 0 and extracted_count < max_frames:
                # 构建输出文件名（使用原视频文件名作为前缀）
                video_name = Path(video_path).stem
                frame_filename = f"{video_name}_{frame_count:03d}.jpg"
                frame_path = os.path.join(output_dir, frame_filename)
                
                # 保存帧
                success = cv2.imwrite(frame_path, frame)
                if success:
                    extracted_count += 1
                    frame_indices.append(frame_count)
                    print(f"   ✅ 提取帧 {frame_count:03d} -> {frame_filename}")
                else:
                    print(f"   ❌ 保存帧失败: {frame_count:03d}")
                
                # 达到最大帧数后停止
                if extracted_count >= max_frames:
                    break
            
            frame_count += 1
        
        # 释放视频对象
        cap.release()
        
        print(f"   📊 提取完成: {extracted_count}/{max_frames} 帧")
        print(f"   📍 帧索引: {frame_indices}")
        
        return True
        
    except Exception as e:
        print(f"❌ 处理视频时出错: {e}")
        return False

def process_all_videos(input_dir, output_base_dir, frame_interval=5, max_frames=6):
    """
    处理目录下的所有视频文件
    
    Args:
        input_dir: 输入视频目录
        output_base_dir: 输出基础目录
        frame_interval: 帧间隔
        max_frames: 最大提取帧数
    """
    # 检查输入目录是否存在
    if not os.path.exists(input_dir):
        print(f"❌ 输入目录不存在: {input_dir}")
        return
    
    # 创建输出基础目录
    os.makedirs(output_base_dir, exist_ok=True)
    
    # 查找所有mp4文件
    video_pattern = os.path.join(input_dir, "**/*.mp4")
    video_files = glob.glob(video_pattern, recursive=True)
    
    if not video_files:
        print(f"❌ 在 {input_dir} 中未找到mp4文件")
        return
    
    print(f"🎬 找到 {len(video_files)} 个视频文件")
    print("=" * 60)
    
    # 统计变量
    total_videos = len(video_files)
    success_count = 0
    error_count = 0
    
    # 处理每个视频文件
    for i, video_path in enumerate(video_files, 1):
        print(f"\n[{i}/{total_videos}] 处理视频: {Path(video_path).name}")
        
        # 构建输出目录（使用视频文件名，不含扩展名）
        video_name = Path(video_path).stem
        output_dir = os.path.join(output_base_dir, video_name)
        
        # 提取帧
        if extract_frames_from_video(video_path, output_dir, frame_interval, max_frames):
            success_count += 1
        else:
            error_count += 1
        
        print("-" * 40)
    
    # 打印最终统计信息
    print("\n" + "=" * 60)
    print("🎯 处理完成！统计信息：")
    print(f"总视频数: {total_videos}")
    print(f"成功处理: {success_count}")
    print(f"处理失败: {error_count}")
    print(f"帧间隔: 每{frame_interval}帧")
    print(f"最大帧数: {max_frames}")
    print("=" * 60)

def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="从视频文件中提取帧，每5帧提取一帧，最多提取6帧",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python get_frame_from_video.py
  python get_frame_from_video.py --interval 10 --max-frames 8
  python get_frame_from_video.py --input-dir ./videos --output-dir ./frames
        """
    )
    
    parser.add_argument(
        "--input-dir", 
        default="./track1_video",
        help="输入视频目录 (默认: ./track1_video)"
    )
    
    parser.add_argument(
        "--output-dir", 
        default="./track1_video_process",
        help="输出帧目录 (默认: ./track1_video_process)"
    )
    
    parser.add_argument(
        "--interval", 
        type=int, 
        default=5,
        help="帧间隔，每几帧提取一帧 (默认: 5)"
    )
    
    parser.add_argument(
        "--max-frames", 
        type=int, 
        default=6,
        help="最大提取帧数 (默认: 6)"
    )
    
    args = parser.parse_args()
    
    print("🎬 视频帧提取工具")
    print("=" * 50)
    print(f"输入目录: {args.input_dir}")
    print(f"输出目录: {args.output_dir}")
    print(f"帧间隔: 每{args.interval}帧")
    print(f"最大帧数: {args.max_frames}")
    print("=" * 50)
    
    # 处理所有视频
    process_all_videos(
        input_dir=args.input_dir,
        output_base_dir=args.output_dir,
        frame_interval=args.interval,
        max_frames=args.max_frames
    )

if __name__ == "__main__":
    main()
