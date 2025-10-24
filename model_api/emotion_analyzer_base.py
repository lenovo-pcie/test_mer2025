#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
情绪分析器基础类
提供所有情绪分析器共用的基础功能
"""

import os
import io
import base64
from PIL import Image
import cv2
import numpy as np

class EmotionAnalyzerBase:
    """情绪分析器基础类"""
    
    def __init__(self, api_key=None):
        """初始化基础类"""
        self.api_key = api_key
        
    def _get_default_result(self):
        """获取默认结果"""
        return {
            "has_face": False,
            "emotion": "neutral",
            "confidence": 0.0,
            "emotion_level": 0.0
        }
    
    def image_to_base64(self, image):
        """将图像转换为base64字符串"""
        try:
            # 检查图像类型并处理
            if hasattr(image, 'size'):  # PIL Image对象
                print(f"   🔄 检测到PIL Image，直接转换为base64")
                
                # 处理RGBA模式（转换为RGB）
                if image.mode == 'RGBA':
                    print(f"   🔄 检测到RGBA模式，转换为RGB模式")
                    # 创建白色背景
                    background = Image.new('RGB', image.size, (255, 255, 255))
                    # 将RGBA图像粘贴到白色背景上
                    background.paste(image, mask=image.split()[-1])  # 使用alpha通道作为mask
                    image = background
                    print(f"   ✅ RGBA已转换为RGB模式")
                
                # 直接使用PIL Image转换为base64
                buffer = io.BytesIO()
                image.save(buffer, format='JPEG')
                img_str = base64.b64encode(buffer.getvalue()).decode()
                return img_str
                
            elif hasattr(image, 'shape'):  # OpenCV (NumPy array) 图像
                print(f"   🔄 检测到OpenCV图像，转换为base64")
                # 确保图像是RGB格式
                if len(image.shape) == 3:
                    if image.shape[2] == 3:  # BGR格式
                        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    elif image.shape[2] == 4:  # BGRA格式
                        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
                    else:
                        image_rgb = image
                else:
                    # 灰度图像转换为RGB
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                
                # 转换为PIL Image然后保存为JPEG
                pil_image = Image.fromarray(image_rgb)
                buffer = io.BytesIO()
                pil_image.save(buffer, format='JPEG')
                img_str = base64.b64encode(buffer.getvalue()).decode()
                return img_str
                
            else:
                print(f"   ❌ 不支持的图像类型: {type(image)}")
                return None
                
        except Exception as e:
            print(f"   ❌ 图像转换失败: {e}")
            return None
    
    def _log_analysis_start(self, image_count):
        """记录分析开始"""
        print(f"🔍 开始情绪分析，输入图像数量: {image_count}")
    
    def _log_image_info(self, image, index):
        """记录图像信息"""
        if hasattr(image, 'size'):  # PIL Image
            print(f"   📸 图像 {index + 1}: 尺寸={image.size}, 模式={image.mode}")
        elif hasattr(image, 'shape'):  # OpenCV
            print(f"   📸 图像 {index + 1}: 尺寸={image.shape}, 类型={image.dtype}")
        else:
            print(f"   📸 图像 {index + 1}: 类型={type(image)}")
    
    def _log_base64_encoding(self, success, image_index):
        """记录base64编码结果"""
        if success:
            print(f"   ✅ 图像 {image_index + 1} base64编码成功")
        else:
            print(f"   ❌ 图像 {image_index + 1} base64编码失败")
    
    def _log_api_request(self, model_name, image_count):
        """记录API请求"""
        print(f"   📡 [{model_name}] 发送API请求，图像数量: {image_count}")
    
    def _log_api_response(self, model_name, success, response_info=""):
        """记录API响应"""
        if success:
            print(f"   ✅ [{model_name}] API调用成功")
            if response_info:
                print(f"      📊 响应信息: {response_info}")
        else:
            print(f"   ❌ [{model_name}] API调用失败")
    
    def _log_json_extraction(self, model_name, success):
        """记录JSON提取结果"""
        if success:
            print(f"   ✅ [{model_name}] JSON提取成功")
        else:
            print(f"   ❌ [{model_name}] JSON提取失败")
    
    def _log_json_parsing(self, model_name, success, parsed_data=None):
        """记录JSON解析结果"""
        if success:
            print(f"   ✅ [{model_name}] JSON解析成功")
            if parsed_data:
                print(f"      📋 解析结果: {parsed_data}")
        else:
            print(f"   ❌ [{model_name}] JSON解析失败")
    
    def _log_analysis_complete(self, model_name, success_count, total_count):
        """记录分析完成"""
        if success_count == total_count:
            print(f"   🎉 [{model_name}] 所有图像分析完成: {success_count}/{total_count}")
        else:
            print(f"   ⚠️  [{model_name}] 部分图像分析完成: {success_count}/{total_count}")
    
    def _log_error(self, model_name, error_msg, details=""):
        """记录错误信息"""
        print(f"   ❌ [{model_name}] 错误: {error_msg}")
        if details:
            print(f"      🔍 详细信息: {details}") 