import cv2
import requests
import json
import time
import base64
import io
from PIL import Image
import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from emotion_analyzer_base import EmotionAnalyzerBase
except ImportError:
    from .emotion_analyzer_base import EmotionAnalyzerBase

try:
    from config import ZHIPU_API_KEY
except ImportError:
    ZHIPU_API_KEY = None

class EmotionAnalyzerZhipu(EmotionAnalyzerBase):
    def __init__(self, api_key=None):
        # 如果没有提供api_key，使用配置文件中的密钥
        if api_key is None:
            api_key = ZHIPU_API_KEY
        
        if api_key is None:
            raise ValueError("Zhipu API密钥未配置，请在config.py中设置ZHIPU_API_KEY或传入api_key参数")
            
        super().__init__(api_key)
    

    def analyze_emotion(self, images):
        """使用智谱AI API分析多张图像中的情绪 - 单张分析方式"""
        print(f"🔍 [Zhipu] 开始情绪分析，输入图像数量: {len(images)}")
        
        prompt = f"""请仔细分析这张图片中人物的情绪状态。请仔细观察人物的面部表情、眼神、嘴角、眉毛等细节，识别出最明显的情绪特征。

请严格按照以下JSON格式返回结果，不要添加任何其他内容：

{{
    "emotion": "neutral/happy/angry/sad/surprise/worried",
    "confidence": 0.95,
    "has_face": true,
    "emotion_level": 0.7
}}

分析要求：
- 情绪类型：neutral(中立)、happy(快乐)、angry(愤怒)、sad(悲伤)、surprise(惊讶)、worried(担忧)
- 重要：请仔细观察微表情和情绪线索，不要轻易判断为"neutral"
- 情绪识别指导：
  * 嘴角上扬、眼睛微眯、脸颊鼓起 → happy
  * 眉头紧皱、眼神锐利、嘴角下垂 → angry  
  * 眼神黯淡、嘴角下垂、表情沉重 → sad
  * 眼睛睁大、嘴巴张开、眉毛上扬 → surprise
  * 眉头微皱、眼神担忧、表情紧张 → worried
  * 只有在完全无法识别任何情绪特征时才返回"neutral"
- 置信度：0.0-1.0之间的小数，表示分析结果的可靠程度
- 是否检测到人脸：true表示检测到人脸，false表示未检测到人脸
- 情绪强度：0.0-1.0之间的小数，表示情绪强度
- 无人脸时：has_face=false, emotion="neutral", confidence=0.0, emotion_level=0.0"""
        
        print(f"📝 [Zhipu] 使用提示词长度: {len(prompt)} 字符")
        
        try:
            from zhipuai import ZhipuAI
            client = ZhipuAI(api_key=self.api_key)
            print(f"✅ [Zhipu] 成功创建API客户端")
            
            results = []
            start_time = time.time()
            
            print(f"🌐 [Zhipu] 正在调用API分析 {len(images)} 张图片...")
            
            for i, image in enumerate(images):
                print(f"\n🖼️  [Zhipu] 处理第 {i+1}/{len(images)} 张图片...")
                
                # 获取图像信息
                try:
                    width, height = image.size
                    mode = image.mode
                    format_name = getattr(image, 'format', 'Unknown')
                    print(f"   📊 图像信息: {width}x{height}, {mode}, {format_name}")
                except Exception as e:
                    print(f"   ⚠️  获取图像信息失败: {e}")
                
                # 准备单张图片的base64数据
                image_start_time = time.time()
                image_base64 = self.image_to_base64(image)
                image_end_time = time.time()
                base64_time = image_end_time - image_start_time
                print(f"   🔄 Base64编码耗时: {base64_time:.3f}秒")
                print(f"   📏 Base64数据长度: {len(image_base64)} 字符")
                
                image_content = {
                    "type": "image_url", 
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                }
                
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            image_content
                        ]
                    }
                ]
                
                print(f"   📤 发送请求到Zhipu API...")
                api_start_time = time.time()
                
                response = client.chat.completions.create(
                    model="glm-4v-flash",
                    messages=messages,
                    extra_body={"temperature": 0.1, "max_tokens": 1024}  # 降低temperature提高一致性
                )
                
                api_end_time = time.time()
                api_time = api_end_time - api_start_time
                print(f"   ⏱️  API调用耗时: {api_time:.3f}秒")
                
                # 智谱API返回格式
                if hasattr(response, 'choices') and len(response.choices) > 0:
                    content = response.choices[0].message.content
                    print(f"   📥 收到API响应，内容长度: {len(content)} 字符")
                    print(f"   📄 原始响应内容: {content[:200]}{'...' if len(content) > 200 else ''}")
                    
                    import re
                    json_match = re.search(r'\{.*\}', content, re.DOTALL)
                    if json_match:
                        json_str = json_match.group()
                        print(f"   🔍 提取到JSON字符串，长度: {len(json_str)} 字符")
                        print(f"   📋 提取的JSON: {json_str}")
                        
                        try:
                            result_data = json.loads(json_str)
                            print(f"   ✅ JSON解析成功")
                            print(f"      📊 解析结果:")
                            print(f"         - has_face: {result_data.get('has_face', 'N/A')}")
                            print(f"         - emotion: {result_data.get('emotion', 'N/A')}")
                            print(f"         - confidence: {result_data.get('confidence', 'N/A')}")
                            print(f"         - emotion_level: {result_data.get('emotion_level', 'N/A')}")
                            
                            results.append(result_data)
                            print(f"   🎯 图片 {i+1}/{len(images)} 分析成功")
                            
                        except json.JSONDecodeError as json_error:
                            print(f"   ❌ JSON解析失败: {json_error}")
                            print(f"      🔍 问题JSON: {json_str}")
                            results.append(self._get_default_result())
                    else:
                        print(f"   ❌ 未找到JSON格式响应")
                        print(f"      🔍 完整响应内容: {content}")
                        results.append(self._get_default_result())
                else:
                    print(f"   ❌ API响应格式异常")
                    print(f"      🔍 响应对象: {response}")
                    results.append(self._get_default_result())
            
            end_time = time.time()
            total_time = end_time - start_time
            print(f"\n✅ [Zhipu] 所有图片分析完成")
            print(f"   📊 总耗时: {total_time:.2f}秒")
            print(f"   📈 平均每张图片: {total_time/len(images):.2f}秒")
            print(f"   🎯 成功分析: {len([r for r in results if r != self._get_default_result()])}/{len(images)} 张")
            
            return results
            
        except ImportError:
            print("❌ [Zhipu] 未安装zhipuai库，请运行: pip install zhipuai")
            return [self._get_default_result() for _ in images]
        except Exception as e:
            print(f"❌ [Zhipu] API调用失败: {e}")
            import traceback
            traceback.print_exc()
            return [self._get_default_result() for _ in images]
