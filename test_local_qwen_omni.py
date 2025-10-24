#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试本地Qwen Omni模型接口
"""

import os
import sys
import time
from PIL import Image

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from model_api.emotion_analyzer_local_qwen_omni import EmotionAnalyzerLocalQwenOmni
except ImportError:
    print("❌ 无法导入本地Qwen Omni模型接口")
    sys.exit(1)

def test_image_analysis():
    """测试图像分析功能"""
    print("\n" + "="*50)
    print("测试图像分析功能")
    print("="*50)
    
    # 创建模型实例
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                              "model", "Qwen3-Omni-30B-A3B-Instruct")
    analyzer = EmotionAnalyzerLocalQwenOmni(model_path=model_path)
    
    # 查找测试图像
    test_images = []
    
    # 从track1_data_process目录查找测试图像
    process_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "track1_data_process")
    if os.path.exists(process_dir):
        for root, dirs, files in os.walk(process_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_path = os.path.join(root, file)
                    try:
                        img = Image.open(image_path)
                        test_images.append(img)
                        print(f"✅ 找到测试图像: {image_path}")
                        if len(test_images) >= 3:  # 最多测试3张图像
                            break
                    except Exception as e:
                        print(f"⚠️  无法加载图像 {image_path}: {e}")
            if len(test_images) >= 3:
                break
    
    if not test_images:
        print("❌ 未找到测试图像，创建一个简单的测试图像")
        # 创建一个简单的测试图像
        test_images.append(Image.new('RGB', (224, 224), color='blue'))
    
    # 执行分析
    if test_images:
        print(f"\n🔍 开始分析 {len(test_images)} 张图像...")
        start_time = time.time()
        
        try:
            results = analyzer.analyze_emotion(test_images)
            
            end_time = time.time()
            print(f"\n✅ 分析完成，耗时: {end_time - start_time:.2f}秒")
            
            # 打印结果
            for i, result in enumerate(results):
                print(f"\n📊 图像 {i+1} 分析结果:")
                print(f"   - 情绪: {result.get('emotion', 'N/A')}")
                print(f"   - 置信度: {result.get('confidence', 'N/A')}")
                print(f"   - 检测到人脸: {result.get('has_face', 'N/A')}")
                print(f"   - 情绪强度: {result.get('emotion_level', 'N/A')}")
                
        except Exception as e:
            print(f"❌ 分析失败: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("❌ 没有可用的测试图像")

def test_video_analysis():
    """测试视频分析功能"""
    print("\n" + "="*50)
    print("测试视频分析功能")
    print("="*50)
    
    # 创建模型实例
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                              "model", "Qwen3-Omni-30B-A3B-Instruct")
    analyzer = EmotionAnalyzerLocalQwenOmni(model_path=model_path)
    
    # 查找测试视频
    test_video = None
    video_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "track1_video")
    
    if os.path.exists(video_dir):
        for file in os.listdir(video_dir):
            if file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                test_video = os.path.join(video_dir, file)
                print(f"✅ 找到测试视频: {test_video}")
                break
    
    if not test_video:
        print("❌ 未找到测试视频，跳过视频分析测试")
        return
    
    # 执行分析
    print(f"\n🔍 开始分析视频...")
    start_time = time.time()
    
    try:
        result = analyzer.analyze_videofile(test_video)
        
        end_time = time.time()
        print(f"\n✅ 分析完成，耗时: {end_time - start_time:.2f}秒")
        
        # 打印结果
        print(f"\n📊 视频分析结果:")
        print(f"   - 情绪: {result.get('emotion', 'N/A')}")
        print(f"   - 置信度: {result.get('confidence', 'N/A')}")
        print(f"   - 检测到人脸: {result.get('has_face', 'N/A')}")
        print(f"   - 情绪强度: {result.get('emotion_level', 'N/A')}")
        
    except Exception as e:
        print(f"❌ 分析失败: {e}")
        import traceback
        traceback.print_exc()

def main():
    """主函数"""
    print("🧪 本地Qwen Omni模型接口测试")
    print("="*50)
    
    # 检查模型路径
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                              "model", "Qwen3-Omni-30B-A3B-Instruct")
    if not os.path.exists(model_path):
        print(f"❌ 模型路径不存在: {model_path}")
        print("💡 请确保模型已下载到指定路径")
        return
    
    # 测试图像分析
    test_image_analysis()
    
    # 测试视频分析
    test_video_analysis()
    
    print("\n" + "="*50)
    print("测试完成")
    print("="*50)

if __name__ == "__main__":
    main()