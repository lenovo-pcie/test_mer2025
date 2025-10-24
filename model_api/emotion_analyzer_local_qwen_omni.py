import cv2
import json
import time
import base64
import io
from PIL import Image
import sys
import os
import torch
import numpy as np
from transformers import AutoModel, AutoTokenizer
import re

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from emotion_analyzer_base import EmotionAnalyzerBase
except ImportError:
    from .emotion_analyzer_base import EmotionAnalyzerBase

class EmotionAnalyzerLocalQwenOmni(EmotionAnalyzerBase):
    def __init__(self, model_path=None):
        """
        初始化本地Qwen Omni模型
        
        参数:
            model_path (str): 本地模型路径，默认为 ../model/Qwen3-Omni-30B-A3B-Instruct
        """
        if model_path is None:
            # 默认模型路径
            model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                     "model", "Qwen3-Omni-30B-A3B-Instruct")
        
        self.model_path = model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.tokenizer = None
        self.model_loaded = False
        
        super().__init__()
        
        print(f"🔧 [本地Qwen Omni] 初始化本地模型")
        print(f"   📂 模型路径: {self.model_path}")
        print(f"   💻 设备: {self.device}")
        
        # 检查模型路径是否存在
        if not os.path.exists(self.model_path):
            print(f"   ❌ 模型路径不存在: {self.model_path}")
            print(f"   💡 请确保模型已下载到指定路径")
            return
        
        # 延迟加载模型，只在需要时加载
        print(f"   ✅ 本地Qwen Omni初始化完成，模型将在首次使用时加载")
    
    def _load_model(self):
        """加载本地模型和分词器"""
        if self.model_loaded:
            return True
            
        try:
            print(f"🔄 [本地Qwen Omni] 正在加载模型...")
            start_time = time.time()
            
            # 加载分词器
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, 
                trust_remote_code=True
            )
            
            # 加载模型
            self.model = AutoModel.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True
            ).eval()
            
            if self.device == "cpu":
                self.model = self.model.to(self.device)
            
            load_time = time.time() - start_time
            print(f"   ✅ 模型加载完成，耗时: {load_time:.2f}秒")
            self.model_loaded = True
            return True
            
        except Exception as e:
            print(f"   ❌ 模型加载失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def analyze_emotion(self, images):
        """使用本地Qwen Omni模型分析多张图像中的情绪"""
        print(f"🔍 [本地Qwen Omni] 开始情绪分析，输入图像数量: {len(images)}")
        
        # 确保模型已加载
        if not self._load_model():
            print(f"   ❌ 模型加载失败，返回默认结果")
            return [self._get_default_result() for _ in images]
        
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
        
        print(f"📝 [本地Qwen Omni] 使用提示词长度: {len(prompt)} 字符")
        
        try:
            results = []
            start_time = time.time()
            
            print(f"🧠 [本地Qwen Omni] 正在分析 {len(images)} 张图片...")
            
            for i, image in enumerate(images):
                print(f"\n🖼️  [本地Qwen Omni] 处理第 {i+1}/{len(images)} 张图片...")
                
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
                
                # 确保图像是RGB格式
                if image.mode != 'RGB':
                    if image.mode == 'RGBA':
                        # 创建白色背景
                        background = Image.new('RGB', image.size, (255, 255, 255))
                        background.paste(image, mask=image.split()[-1])
                        image = background
                    else:
                        image = image.convert('RGB')
                
                # 调整图像大小以适应模型输入
                max_size = 512
                if max(image.size) > max_size:
                    ratio = max_size / max(image.size)
                    new_size = (int(image.size[0] * ratio), int(image.size[1] * ratio))
                    image = image.resize(new_size, Image.LANCZOS)
                    print(f"   🔄 图像已调整为: {new_size}")
                
                image_end_time = time.time()
                prep_time = image_end_time - image_start_time
                print(f"   🔄 图像预处理耗时: {prep_time:.3f}秒")
                
                # 构建输入
                inference_start_time = time.time()
                
                try:
                    # 使用模型进行推理
                    query = prompt
                    history = None
                    
                    # 使用模型处理图像和文本
                    response, history = self.model.chat(
                        self.tokenizer,
                        query=query,
                        image=image,
                        history=history,
                        return_history=True
                    )
                    
                    inference_time = time.time() - inference_start_time
                    print(f"   ⏱️  模型推理耗时: {inference_time:.3f}秒")
                    print(f"   📥 收到模型响应，内容长度: {len(response)} 字符")
                    print(f"   📄 原始响应内容: {response[:200]}{'...' if len(response) > 200 else ''}")
                    
                    # 解析JSON响应
                    json_match = re.search(r'```json\s*(\{.*\})\s*```', response, re.DOTALL)
                    if not json_match:
                        json_match = re.search(r'\{.*\}', response, re.DOTALL)
                    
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
                        print(f"      🔍 完整响应内容: {response}")
                        results.append(self._get_default_result())
                        
                except Exception as model_error:
                    print(f"   ❌ 模型推理异常: {model_error}")
                    import traceback
                    traceback.print_exc()
                    results.append(self._get_default_result())
            
            end_time = time.time()
            total_time = end_time - start_time
            print(f"\n✅ [本地Qwen Omni] 所有图片分析完成")
            print(f"   📊 总耗时: {total_time:.2f}秒")
            print(f"   📈 平均每张图片: {total_time/len(images):.2f}秒")
            print(f"   🎯 成功分析: {len([r for r in results if r != self._get_default_result()])}/{len(images)} 张")
            
            return results
            
        except Exception as e:
            print(f"❌ [本地Qwen Omni] 分析失败: {e}")
            import traceback
            traceback.print_exc()
            # 确保返回与输入图像数量相同的默认结果
            return [self._get_default_result() for _ in images]

    def analyze_videofile(self, video_path, model_name=None, target_fps=30, max_frames=200):
        """使用本地Qwen Omni模型分析视频文件中的情绪

        参数:
            video_path (str): 本地视频文件路径，例如 track1_video/xxx.mp4
            model_name (str|None): 覆盖使用的底层模型名（本地模型不使用此参数）
            target_fps (int): 抽帧速率（每秒几帧），默认30
            max_frames (int): 最多抽取的帧数，默认200

        返回:
            dict: 与图片分析一致的JSON结果，包含 keys: has_face, emotion, confidence, emotion_level
        """
        import os
        import time
        import json

        if not os.path.exists(video_path):
            print(f"❌ [本地Qwen Omni] 视频文件不存在: {video_path}")
            return self._get_default_result()

        # 确保模型已加载
        if not self._load_model():
            print(f"   ❌ 模型加载失败，返回默认结果")
            return self._get_default_result()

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
            print(f"🎬 [本地Qwen Omni] 开始处理视频: {os.path.basename(video_path)}")
            
            # 读取视频文件
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                print(f"   ❌ 无法打开视频文件")
                return self._get_default_result()
            
            # 获取视频信息
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0
            
            print(f"   📹 视频信息: {frame_count}帧, {fps:.2f}fps, {duration:.2f}秒")
            
            # 计算抽帧间隔
            if target_fps <= 0:
                target_fps = 30
            if max_frames <= 0:
                max_frames = 200
                
            frame_interval = max(1, int(fps / target_fps))
            actual_frames = min(frame_count // frame_interval, max_frames)
            
            print(f"   🔄 抽帧设置: 每{frame_interval}帧取1帧, 最多{max_frames}帧, 实际抽取{actual_frames}帧")
            
            # 抽取视频帧
            frames = []
            frame_indices = []
            
            for i in range(0, frame_count, frame_interval):
                if len(frames) >= max_frames:
                    break
                    
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ret, frame = cap.read()
                
                if ret:
                    # 转换BGR到RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    # 转换为PIL图像
                    pil_image = Image.fromarray(frame_rgb)
                    frames.append(pil_image)
                    frame_indices.append(i)
                else:
                    print(f"   ⚠️  无法读取第{i}帧")
            
            cap.release()
            
            if not frames:
                print(f"   ❌ 无法从视频中提取有效帧")
                return self._get_default_result()
            
            print(f"   ✅ 成功提取{len(frames)}帧")
            
            # 分析所有帧的情绪
            frame_results = self.analyze_emotion(frames)
            
            # 统计结果
            if not frame_results:
                return self._get_default_result()
            
            # 计算加权平均结果
            total_confidence = 0
            emotion_counts = {}
            has_face_count = 0
            total_emotion_level = 0
            
            for result in frame_results:
                if result.get("has_face", False):
                    has_face_count += 1
                    total_confidence += result.get("confidence", 0)
                    total_emotion_level += result.get("emotion_level", 0)
                    
                    emotion = result.get("emotion", "neutral")
                    if emotion not in emotion_counts:
                        emotion_counts[emotion] = 0
                    emotion_counts[emotion] += 1
            
            # 确定主要情绪
            dominant_emotion = "neutral"
            if emotion_counts:
                dominant_emotion = max(emotion_counts.keys(), key=lambda x: emotion_counts[x])
            
            # 计算平均置信度和情绪强度
            avg_confidence = total_confidence / len(frame_results) if frame_results else 0
            avg_emotion_level = total_emotion_level / len(frame_results) if frame_results else 0
            
            # 是否检测到人脸
            has_face = has_face_count > 0
            
            # 构建结果
            result = {
                "emotion": dominant_emotion,
                "confidence": avg_confidence,
                "has_face": has_face,
                "emotion_level": avg_emotion_level
            }
            
            print(f"   📊 视频分析结果:")
            print(f"      - 主要情绪: {dominant_emotion}")
            print(f"      - 平均置信度: {avg_confidence:.2f}")
            print(f"      - 检测到人脸: {has_face}")
            print(f"      - 平均情绪强度: {avg_emotion_level:.2f}")
            
            return result
            
        except Exception as e:
            print(f"❌ [本地Qwen Omni] 视频分析失败: {e}")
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