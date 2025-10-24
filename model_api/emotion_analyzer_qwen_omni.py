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

class EmotionAnalyzerQwenOmni(EmotionAnalyzerBase):
    def __init__(self, api_key=None):
        if api_key is None:
            raise ValueError("Qwen API密钥未配置，请传入api_key参数")
            
        super().__init__(api_key)
        self.base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    

    def analyze_emotion(self, images):
        """使用Qwen API分析多张图像中的情绪"""
        print(f"🔍 [Qwen] 开始情绪分析，输入图像数量: {len(images)}")
        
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
- 无人脸时：has_face=false, emotion="neutral", confidence=0.0, emotion_level=0.0
"""
        
        print(f"📝 [Qwen] 使用提示词长度: {len(prompt)} 字符")
        
        try:
            import dashscope
            from dashscope import MultiModalConversation
            print(f"✅ [Qwen] 成功导入dashscope库")
            
            results = []
            start_time = time.time()
            
            print(f"🌐 [Qwen] 正在调用API分析 {len(images)} 张图片...")
            
            for i, image in enumerate(images):
                print(f"\n🖼️  [Qwen] 处理第 {i+1}/{len(images)} 张图片...")
                
                # 获取图像信息
                try:
                    width, height = image.size
                    mode = image.mode
                    format_name = getattr(image, 'format', 'Unknown')
                    print(f"   📊 图像信息: {width}x{height}, {mode}, {format_name}")
                except Exception as e:
                    print(f"   ⚠️  获取图像信息失败: {e}")
                
                # 准备图像数据
                image_start_time = time.time()
                image_base64 = self.image_to_base64(image)
                image_end_time = time.time()
                base64_time = image_end_time - image_start_time
                print(f"   🔄 Base64编码耗时: {base64_time:.3f}秒")
                print(f"   📏 Base64数据长度: {len(image_base64)} 字符")
                
                # 构建消息，使用dashscope要求的格式
                messages = [
                    {
                        'role': 'user',
                        'content': [
                            {'text': prompt},
                            {'image': f"data:image/jpeg;base64,{image_base64}"}
                        ]
                    }
                ]
                
                print(f"   📤 发送请求到Qwen API...")
                api_start_time = time.time()
                
                try:
                    # 使用dashscope库调用多模态API
                    import dashscope
                    from dashscope import MultiModalConversation
                    
                    print(f"   📤 调用dashscope.MultiModalConversation.call...")
                    response = MultiModalConversation.call(
                        # model='qwen3-omni-flash-realtime-2025-09-15',  # 使用新的模型
                        model='qwen3-omni-flash-2025-09-15',  # 使用新的模型
                        # model='qwen3-omni-flash',  # 使用新的模型
                        messages=messages,
                        api_key=self.api_key
                    )
                    
                    print(f"   📊 API响应对象: {response}")
                    print(f"   📊 API响应类型: {type(response)}")
                    if hasattr(response, 'status_code'):
                        print(f"   📊 API响应状态码: {response.status_code}")
                    if hasattr(response, 'output'):
                        print(f"   📊 API响应output: {response.output}")
                        print(f"   📊 API响应output类型: {type(response.output)}")
                    if hasattr(response, 'request_id'):
                        print(f"   📊 请求ID: {response.request_id}")
                        
                except Exception as api_error:
                    print(f"   ❌ 调用Qwen API时发生异常: {api_error}")
                    import traceback
                    traceback.print_exc()
                    results.append(self._get_default_result())
                    continue
                
                api_end_time = time.time()
                api_time = api_end_time - api_start_time
                print(f"   ⏱️  API调用耗时: {api_time:.3f}秒")
                
                # 添加对API响应的检查
                if response is None:
                    print(f"   ❌ API调用返回None")
                    results.append(self._get_default_result())
                    continue
                    
                if not hasattr(response, 'status_code'):
                    print(f"   ❌ API响应缺少status_code属性")
                    results.append(self._get_default_result())
                    continue
                
                if response.status_code == 200:
                    # 检查response.output是否存在且不为None
                    if not hasattr(response, 'output') or response.output is None:
                        print(f"   ❌ API响应缺少output或output为None")
                        results.append(self._get_default_result())
                        continue
                        
                    # 检查output是否为有效的字典/对象
                    if response.output is None:
                        print(f"   ❌ API响应output为None")
                        results.append(self._get_default_result())
                        continue
                        
                    if not hasattr(response.output, 'choices') or response.output.choices is None:
                        print(f"   ❌ API响应缺少choices或choices为None")
                        results.append(self._get_default_result())
                        continue
                        
                    if len(response.output.choices) == 0:
                        print(f"   ❌ API响应choices为空")
                        results.append(self._get_default_result())
                        continue
                        
                    if not hasattr(response.output.choices[0], 'message'):
                        print(f"   ❌ API响应缺少message")
                        results.append(self._get_default_result())
                        continue
                        
                    if not hasattr(response.output.choices[0].message, 'content'):
                        print(f"   ❌ API响应缺少content")
                        results.append(self._get_default_result())
                        continue
                        
                    if not response.output.choices[0].message.content:
                        print(f"   ❌ API响应content为空")
                        results.append(self._get_default_result())
                        continue
                    
                    # 正确处理content格式
                    content_data = response.output.choices[0].message.content[0]
                    if isinstance(content_data, dict) and 'text' in content_data:
                        content = content_data['text']
                    elif isinstance(content_data, str):
                        content = content_data
                    else:
                        print(f"   ❌ 无法识别的content格式: {type(content_data)}")
                        print(f"      🔍 content内容: {content_data}")
                        results.append(self._get_default_result())
                        continue
                    
                    print(f"   📥 收到API响应，内容长度: {len(content)} 字符")
                    print(f"   📄 原始响应内容: {content[:200]}{'...' if len(content) > 200 else ''}")
                    
                    # 解析JSON响应
                    import re
                    # 处理可能包含在代码块中的JSON
                    json_match = re.search(r'```json\s*(\{.*\})\s*```', content, re.DOTALL)
                    if not json_match:
                        json_match = re.search(r'\{.*\}', content, re.DOTALL)
                    
                    if json_match:
                        json_str = json_match.group(1) if '```json' in json_match.group() else json_match.group()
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
                    print(f"   ❌ API调用失败，状态码: {response.status_code}")
                    if hasattr(response, 'message'):
                        print(f"      🔍 错误信息: {response.message}")
                    results.append(self._get_default_result())
            
            end_time = time.time()
            total_time = end_time - start_time
            print(f"\n✅ [Qwen] 所有图片分析完成")
            print(f"   📊 总耗时: {total_time:.2f}秒")
            print(f"   📈 平均每张图片: {total_time/len(images):.2f}秒")
            print(f"   🎯 成功分析: {len([r for r in results if r != self._get_default_result()])}/{len(images)} 张")
            
            return results
            
        except ImportError:
            print("❌ [Qwen] 未安装dashscope库，请运行: pip install dashscope")
            return [self._get_default_result() for _ in images]
        except Exception as e:
            print(f"❌ [Qwen] API调用失败: {e}")
            import traceback
            traceback.print_exc()
            # 确保返回与输入图像数量相同的默认结果
            return [self._get_default_result() for _ in images]

    def analyze_videofile(self, video_path, model_name=None, target_fps=30, max_frames=200):
        """使用Qwen Omni API直接分析视频文件中的情绪

        参数:
            video_path (str): 本地视频文件路径，例如 track1_video/xxx.mp4
            model_name (str|None): 覆盖使用的底层模型名
            target_fps (int): 抽帧速率（每秒几帧），默认30
            max_frames (int): 最多抽取的帧数，默认200

        返回:
            dict: 与图片分析一致的JSON结果，包含 keys: has_face, emotion, confidence, emotion_level
        """
        import os
        import mimetypes
        import time
        import json
        import base64

        if not os.path.exists(video_path):
            print(f"❌ [Qwen Omni] 视频文件不存在: {video_path}")
            return self._get_default_result()

        mime_type, _ = mimetypes.guess_type(video_path)
        if not mime_type or not mime_type.startswith("video/"):
            # 默认按mp4处理
            mime_type = "video/mp4"

        prompt = f"""请分析这段视频中人物的主要情绪状态。请观看整个视频内容，综合时间线信息进行判断，给出最主要的一类情绪。

请严格按照以下JSON格式返回结果，不要添加任何其他内容：

{{
    "emotion": "neutral/happy/angry/sad/surprise/worried",
    "confidence": 0.95,
    "has_face": true,
    "emotion_level": 0.7
}}

分析要求：
- 情绪类型：neutral(中立)、happy(快乐)、angry(愤怒)、sad(悲伤)、surprise(惊讶)、worried(担忧)
- 优先依据清晰可辨的人脸表情特征；若无人脸或无法辨识，返回neutral且置信度较低
- 仅返回一个最主要的情绪类别
- 置信度与情绪强度在0.0-1.0之间
"""

        try:
            import dashscope
            from dashscope import MultiModalConversation
            
            print(f"✅ [Qwen Omni] 成功导入dashscope库")

            # 读取视频文件并转换为base64
            try:
                with open(video_path, 'rb') as video_file:
                    video_data = video_file.read()
                video_b64 = base64.b64encode(video_data).decode('utf-8')
                print(f"   📹 视频文件读取成功，大小: {len(video_data)} 字节")
            except Exception as e:
                print(f"   ❌ 视频文件读取失败: {e}")
                return self._get_default_result()

            print(f"🌐 [Qwen Omni] 调用API直接分析视频: {os.path.basename(video_path)}")
            
            # 构建包含视频文件的消息
            messages = [
                {
                    'role': 'user',
                    'content': [
                        {'text': prompt},
                        {'video': f"data:{mime_type};base64,{video_b64}"}
                    ]
                }
            ]

            api_start_time = time.time()
            
            try:
                # 使用dashscope库调用多模态API，直接传递视频文件
                response = MultiModalConversation.call(
                    model='qwen3-omni-flash-2025-09-15',
                    messages=messages,
                    api_key=self.api_key
                )
                
                api_time = time.time() - api_start_time
                print(f"   ⏱️  API调用耗时: {api_time:.3f}秒")

                # 检查API响应
                if response is None:
                    print(f"   ❌ API调用返回None")
                    return self._get_default_result()
                    
                if not hasattr(response, 'status_code'):
                    print(f"   ❌ API响应缺少status_code属性")
                    return self._get_default_result()
                
                if response.status_code == 200:
                    # 检查response.output是否存在且不为None
                    if not hasattr(response, 'output') or response.output is None:
                        print(f"   ❌ API响应缺少output或output为None")
                        return self._get_default_result()
                        
                    if not hasattr(response.output, 'choices') or response.output.choices is None:
                        print(f"   ❌ API响应缺少choices或choices为None")
                        return self._get_default_result()
                        
                    if len(response.output.choices) == 0:
                        print(f"   ❌ API响应choices为空")
                        return self._get_default_result()
                        
                    if not hasattr(response.output.choices[0], 'message'):
                        print(f"   ❌ API响应缺少message")
                        return self._get_default_result()
                        
                    if not hasattr(response.output.choices[0].message, 'content'):
                        print(f"   ❌ API响应缺少content")
                        return self._get_default_result()
                        
                    if not response.output.choices[0].message.content:
                        print(f"   ❌ API响应content为空")
                        return self._get_default_result()
                    
                    # 正确处理content格式
                    content_data = response.output.choices[0].message.content[0]
                    if isinstance(content_data, dict) and 'text' in content_data:
                        content = content_data['text']
                    elif isinstance(content_data, str):
                        content = content_data
                    else:
                        print(f"   ❌ 无法识别的content格式: {type(content_data)}")
                        print(f"      🔍 content内容: {content_data}")
                        return self._get_default_result()
                    
                    print(f"   📥 收到API响应，内容长度: {len(content)} 字符")
                    
                    # 解析JSON响应
                    import re
                    json_match = re.search(r'```json\s*(\{.*\})\s*```', content, re.DOTALL)
                    if not json_match:
                        json_match = re.search(r'\{.*\}', content, re.DOTALL)
                    
                    if json_match:
                        json_str = json_match.group(1) if '```json' in json_match.group() else json_match.group()
                        print(f"   🔍 提取到JSON字符串，长度: {len(json_str)} 字符")
                        
                        try:
                            result_data = json.loads(json_str)
                            print(f"   ✅ JSON解析成功")
                            print(f"      📊 解析结果:")
                            print(f"         - has_face: {result_data.get('has_face', 'N/A')}")
                            print(f"         - emotion: {result_data.get('emotion', 'N/A')}")
                            print(f"         - confidence: {result_data.get('confidence', 'N/A')}")
                            print(f"         - emotion_level: {result_data.get('emotion_level', 'N/A')}")
                            
                            return result_data
                            
                        except json.JSONDecodeError as json_error:
                            print(f"   ❌ JSON解析失败: {json_error}")
                            print(f"      🔍 问题JSON: {json_str}")
                            return self._get_default_result()
                    else:
                        print(f"   ❌ 未找到JSON格式的响应")
                        print(f"      🔍 原始响应内容: {content}")
                        return self._get_default_result()
                else:
                    print(f"   ❌ API调用失败，状态码: {response.status_code}")
                    if hasattr(response, 'message'):
                        print(f"      📝 错误信息: {response.message}")
                    return self._get_default_result()
                    
            except Exception as api_error:
                print(f"   ❌ API调用异常: {api_error}")
                import traceback
                traceback.print_exc()
                return self._get_default_result()
                
        except ImportError:
            print("❌ [Qwen] 未安装dashscope库，请运行: pip install dashscope")
            return self._get_default_result()
        except Exception as e:
            print(f"❌ [Qwen] 视频分析失败: {e}")
            import traceback
            traceback.print_exc()
            return self._get_default_result()

    def _get_default_result(self):
        """返回默认的情绪分析结果"""
        return {
            "emotion": "neutral",
            "confidence": 0.0,
            "has_face": False,
            "emotion_level": 0.0
        }