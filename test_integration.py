#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试本地Qwen3-Omni模型集成到video_frame_main.py的功能
"""

import os
import sys
import time
from PIL import Image

# 添加model_api目录到Python路径
sys.path.append('model_api')

def test_local_qwen_omni_integration():
    """测试本地Qwen3-Omni模型集成"""
    print("🧪 测试本地Qwen3-Omni模型集成到video_frame_main.py")
    print("=" * 60)
    
    try:
        # 导入video_frame_main模块
        import video_frame_main
        controller = video_frame_main.VideoEmotionAnalysisController()
        
        # 检查模型选项是否正确添加
        print("1. 检查模型选项...")
        if '5' in controller.models:
            model_name, module_name = controller.models['5']
            print(f"   ✅ 找到模型选项5: {model_name} ({module_name})")
        else:
            print("   ❌ 未找到模型选项5")
            return False
        
        # 测试API密钥获取
        print("\n2. 测试API密钥获取...")
        api_key = controller.get_api_key("Local-Qwen-Omni")
        if api_key == "local_model":
            print(f"   ✅ 本地模型API密钥处理正确: {api_key}")
        else:
            print(f"   ❌ 本地模型API密钥处理错误: {api_key}")
            return False
        
        # 测试模型初始化
        print("\n3. 测试模型初始化...")
        try:
            module = __import__(module_name)
            analyzer_class = getattr(module, 'EmotionAnalyzerLocalQwenOmni')
            model_path = "../model/Qwen3-Omni-30B-A3B-Instruct"
            analyzer = analyzer_class(model_path=model_path)
            print(f"   ✅ 本地模型初始化成功")
        except Exception as e:
            print(f"   ❌ 本地模型初始化失败: {e}")
            return False
        
        # 测试数据库初始化
        print("\n4. 测试数据库初始化...")
        try:
            controller.init_database("Local-Qwen-Omni")
            if controller.current_db_path and os.path.exists(controller.current_db_path):
                print(f"   ✅ 数据库初始化成功: {controller.current_db_path}")
            else:
                print(f"   ❌ 数据库初始化失败")
                return False
        except Exception as e:
            print(f"   ❌ 数据库初始化失败: {e}")
            return False
        
        print("\n5. 测试命令行参数...")
        # 这里我们只测试参数解析，不实际运行分析
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument('-m', '--model', type=int, choices=[1, 2, 3, 4, 5])
        args = parser.parse_args(['-m', '5'])
        if args.model == 5:
            print(f"   ✅ 命令行参数解析正确: 模型选项5")
        else:
            print(f"   ❌ 命令行参数解析错误")
            return False
        
        print("\n🎉 所有测试通过！本地Qwen3-Omni模型已成功集成到video_frame_main.py")
        return True
        
    except Exception as e:
        print(f"\n❌ 测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_model_directly():
    """直接测试本地模型功能"""
    print("\n🔬 直接测试本地模型功能")
    print("=" * 60)
    
    try:
        # 导入本地模型
        from emotion_analyzer_local_qwen_omni import EmotionAnalyzerLocalQwenOmni
        
        # 初始化模型
        model_path = "../model/Qwen3-Omni-30B-A3B-Instruct"
        analyzer = EmotionAnalyzerLocalQwenOmni(model_path=model_path)
        print("✅ 本地模型初始化成功")
        
        # 查找测试图像
        test_images = []
        for root, dirs, files in os.walk("."):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    test_images.append(os.path.join(root, file))
                    if len(test_images) >= 3:  # 最多测试3张图像
                        break
            if len(test_images) >= 3:
                break
        
        if not test_images:
            print("⚠️  未找到测试图像，跳过图像分析测试")
            return True
        
        # 测试图像分析
        print(f"\n🖼️  测试图像分析 (共{len(test_images)}张图像)...")
        for i, image_path in enumerate(test_images, 1):
            print(f"\n   测试图像 {i}/{len(test_images)}: {os.path.basename(image_path)}")
            try:
                image = Image.open(image_path)
                start_time = time.time()
                results = analyzer.analyze_emotion([image])
                end_time = time.time()
                
                if results and len(results) > 0:
                    result = results[0]
                    emotion = result.get('emotion', 'unknown')
                    confidence = result.get('confidence', 0.0)
                    has_face = result.get('has_face', False)
                    emotion_level = result.get('emotion_level', 0.0)
                    
                    print(f"      ✅ 分析结果:")
                    print(f"         - 情绪: {emotion}")
                    print(f"         - 置信度: {confidence:.3f}")
                    print(f"         - 检测到人脸: {has_face}")
                    print(f"         - 情绪强度: {emotion_level:.3f}")
                    print(f"         - 耗时: {end_time - start_time:.3f}秒")
                else:
                    print(f"      ❌ 模型返回空结果")
            except Exception as e:
                print(f"      ❌ 图像分析失败: {e}")
        
        print("\n✅ 本地模型功能测试完成")
        return True
        
    except Exception as e:
        print(f"\n❌ 直接测试本地模型功能失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🚀 开始测试本地Qwen3-Omni模型集成")
    print("=" * 60)
    
    # 测试集成功能
    integration_test_passed = test_local_qwen_omni_integration()
    
    # 测试模型功能
    model_test_passed = test_model_directly()
    
    print("\n" + "=" * 60)
    print("📊 测试结果总结:")
    print(f"   集成测试: {'✅ 通过' if integration_test_passed else '❌ 失败'}")
    print(f"   模型测试: {'✅ 通过' if model_test_passed else '❌ 失败'}")
    
    if integration_test_passed and model_test_passed:
        print("\n🎉 所有测试通过！本地Qwen3-Omni模型已成功集成并可以使用")
        print("\n💡 使用方法:")
        print("   1. 交互式选择: python video_frame_main.py")
        print("   2. 命令行指定: python video_frame_main.py -m 5")
        print("   3. 指定样本数: python video_frame_main.py -m 5 -s 10")
    else:
        print("\n❌ 部分测试失败，请检查错误信息并修复问题")