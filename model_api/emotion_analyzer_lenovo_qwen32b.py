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

class EmotionAnalyzerLenovoQwen32b(EmotionAnalyzerBase):
    def __init__(self, api_key=None):
        if api_key is None:
            raise ValueError("Lenovo-Qwen32b API密钥未配置，请传入api_key参数")
            
        super().__init__(api_key)
        # 远程Ollama服务配置
        self.base_url = "http://211.93.18.61:33434/v1/chat/completions"  # 使用标准的Ollama API端点
        self.model_name = "qwen2.5vl:32b"  # 使用qwen2.5vl:32b模型，支持图像分析
        # 使用传入的API密钥，而不是硬编码的值
        self.api_key = api_key
    

    def analyze_emotion(self, images):
        """使用Lenovo-Qwen32b API分析多张图像中的情绪"""
        print(f"🔍 [Lenovo-Qwen32b] 开始情绪分析，输入图像数量: {len(images)}")
        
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
        
        print(f"📝 [Lenovo-Qwen32b] 使用提示词长度: {len(prompt)} 字符")
        
        try:
            import requests
            print(f"✅ [Lenovo-Qwen32b] 成功导入requests库")
            
            results = []
            start_time = time.time()
            
            print(f"🌐 [Lenovo-Qwen32b] 正在调用API分析 {len(images)} 张图片...")
            
            for i, image in enumerate(images):
                print(f"\n🖼️  [Lenovo-Qwen32b] 处理第 {i+1}/{len(images)} 张图片...")
                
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
                
                # 构建Ollama请求数据
                request_data = {
                    "model": self.model_name,  # 使用配置中的模型名称
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
                            ]
                        }
                    ],
                    "stream": False,
                    "options": {
                        "temperature": 0.1
                    }
                }
                
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}"  # Ollama服务需要API密钥认证
                }
                
                print(f"   📤 发送请求到远程Ollama服务...")
                api_start_time = time.time()
                
                response = requests.post(
                    self.base_url,  # 使用配置中的远程Ollama服务地址
                    headers=headers,
                    json=request_data,
                    timeout=60
                )
                
                api_end_time = time.time()
                api_time = api_end_time - api_start_time
                print(f"   ⏱️  API调用耗时: {api_time:.3f}秒")
                
                if response.status_code == 200:
                    try:
                        result = response.json()
                        if 'choices' in result and len(result['choices']) > 0:
                            content = result['choices'][0]['message']['content']
                            print(f"   📥 收到API响应，内容长度: {len(content)} 字符")
                            print(f"   📄 原始响应内容: {content[:200]}{'...' if len(content) > 200 else ''}")
                            
                            # 解析JSON响应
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
                            print(f"      🔍 响应对象: {result}")
                            results.append(self._get_default_result())
                    except json.JSONDecodeError as e:
                        print(f"   ❌ 响应JSON解析失败: {e}")
                        print(f"      🔍 原始响应: {response.text}")
                        results.append(self._get_default_result())
                else:
                    print(f"   ❌ API调用失败，状态码: {response.status_code}")
                    print(f"      🔍 错误信息: {response.text}")
                    results.append(self._get_default_result())
            
            end_time = time.time()
            total_time = end_time - start_time
            print(f"\n✅ [Lenovo-Qwen32b] 所有图片分析完成")
            print(f"   📊 总耗时: {total_time:.2f}秒")
            print(f"   📈 平均每张图片: {total_time/len(images):.2f}秒")
            print(f"   🎯 成功分析: {len([r for r in results if r != self._get_default_result()])}/{len(images)} 张")
            
            return results
            
        except ImportError:
            print("❌ [Lenovo-Qwen32b] 未安装requests库，请运行: pip install requests")
            return [self._get_default_result() for _ in images]
        except Exception as e:
            print(f"❌ [Lenovo-Qwen32b] API调用失败: {e}")
            import traceback
            traceback.print_exc()
            return [self._get_default_result() for _ in images] 
            return [self._get_default_result() for _ in images] 

    def analyze_videofile(self, video_path, model_name=None, target_fps=30, max_frames=200):
        """使用Lenovo-Qwen32b API分析单个视频文件中的情绪

        参数:
            video_path (str): 本地视频文件路径，例如 track1_video/xxx.mp4
            model_name (str|None): 覆盖使用的底层模型名
            target_fps (int): 抽帧速率（每秒几帧），默认1
            max_frames (int): 最多抽取的帧数，默认8

        返回:
            dict: 与图片分析一致的JSON结果，包含 keys: has_face, emotion, confidence, emotion_level
        """
        import os
        import mimetypes
        import time
        import json
        import base64
        import requests
        import cv2
        from PIL import Image

        if not os.path.exists(video_path):
            print(f"❌ [Lenovo-Qwen32b] 视频文件不存在: {video_path}")
            return self._get_default_result()

        mime_type, _ = mimetypes.guess_type(video_path)
        if not mime_type or not mime_type.startswith("video/"):
            # 默认按mp4处理
            mime_type = "video/mp4"

        prompt = f"""请分析这段视频中人物的主要情绪状态。以下为从视频中均匀抽取的多帧图像，请综合这些帧的时间线信息进行判断，给出最主要的一类情绪。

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
            used_model = model_name if (model_name and isinstance(model_name, str) and model_name.strip()) else self.model_name

            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }

            # 使用 OpenCV 按每秒 target_fps 抽帧（覆盖整个视频时长）
            frames_b64 = []
            try:
                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    print(f"   ❌ 无法打开视频: {video_path}")
                    return self._get_default_result()

                video_fps = cap.get(cv2.CAP_PROP_FPS) or 25
                frame_interval = max(int(round(video_fps / max(1, target_fps))), 1)

                frame_idx = 0
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if frame_idx % frame_interval == 0:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        pil_img = Image.fromarray(frame_rgb)
                        img_b64 = self.image_to_base64(pil_img)
                        if img_b64:
                            frames_b64.append(img_b64)
                            if len(frames_b64) >= max_frames:
                                break
                    frame_idx += 1
                cap.release()
            except Exception as e:
                print(f"   ❌ 抽帧失败: {e}")
                return self._get_default_result()

            if not frames_b64:
                print(f"   ❌ 未能提取到有效帧")
                return self._get_default_result()

            # 组装多帧图像到一次请求
            content_items = [{"type": "text", "text": prompt}]
            image_items = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}} for b64 in frames_b64]
            content_items.extend(image_items)

            request_data = {
                "model": used_model,
                "messages": [
                    {
                        "role": "user",
                        "content": content_items
                    }
                ],
                "stream": False,
                "options": {
                    "temperature": 0.1
                }
            }

            print(f"🌐 [Lenovo-Qwen32b] 调用API分析多帧: {os.path.basename(video_path)} | 模型: {used_model} | 帧数: {len(frames_b64)}")
            api_start_time = time.time()
            response = requests.post(self.base_url, headers=headers, json=request_data, timeout=120)
            api_time = time.time() - api_start_time
            print(f"   ⏱️  API调用耗时: {api_time:.3f}秒")

            if response.status_code == 200:
                try:
                    result = response.json()
                    if 'choices' in result and len(result['choices']) > 0:
                        content = result['choices'][0]['message']['content']
                        print(f"   📥 收到API响应，内容长度: {len(content)} 字符")

                        import re
                        json_match = re.search(r'\{.*\}', content, re.DOTALL)
                        if json_match:
                            json_str = json_match.group()
                            print(f"   🔍 提取到JSON字符串，长度: {len(json_str)} 字符")
                            try:
                                result_data = json.loads(json_str)
                                print(f"   ✅ JSON解析成功")
                                return result_data
                            except json.JSONDecodeError as json_error:
                                print(f"   ❌ JSON解析失败: {json_error}")
                                print(f"      🔍 问题JSON: {json_str}")
                                return self._get_default_result()
                        else:
                            print(f"   ❌ 未找到JSON格式响应")
                            print(f"      🔍 完整响应内容: {content}")
                            return self._get_default_result()
                    else:
                        print(f"   ❌ API响应格式异常")
                        print(f"      🔍 响应对象: {result}")
                        return self._get_default_result()
                except json.JSONDecodeError as e:
                    print(f"   ❌ 响应JSON解析失败: {e}")
                    print(f"      🔍 原始响应: {response.text}")
                    return self._get_default_result()
            else:
                print(f"   ❌ API调用失败，状态码: {response.status_code}")
                print(f"      🔍 错误信息: {response.text}")
                return self._get_default_result()

        except Exception as e:
            print(f"❌ [Lenovo-Qwen32b] 视频分析失败: {e}")
            import traceback
            traceback.print_exc()
            return self._get_default_result()