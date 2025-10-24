#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频截图情绪分析主控程序
分析track1_video_process目录下的视频截图，与CSV标签对比，保存结果到数据库
"""

import os
import csv
import json
import time
import sqlite3
from datetime import datetime
import sys
import glob
from pathlib import Path

# 添加model_api目录到Python路径
sys.path.append('model_api')

class VideoEmotionAnalysisController:
    def __init__(self):
        self.models = {
            '1': ('Zhipu', 'emotion_analyzer_zhipu'),
            '2': ('Qwen', 'emotion_analyzer_qwen'),
            '3': ('Lenovo-Qwen32b', 'emotion_analyzer_lenovo_qwen32b'),
            '4': ('Qwen-Omni', 'emotion_analyzer_qwen_omni'),
            '5': ('Local-Qwen-Omni', 'emotion_analyzer_local_qwen_omni')
        }
        
        self.emotion_mapping = {
            'happy': 'happy', 'sad': 'sad', 'angry': 'angry',
            'neutral': 'neutral', 'worried': 'worried', 'surprise': 'surprise'
        }
        
        # 中英文情绪标签映射
        self.chinese_to_english_mapping = {
            # 高兴类
            '高兴': 'happy', '开心': 'happy', '快乐': 'happy', '喜悦': 'happy', '愉快': 'happy',
            '兴奋': 'happy', '欢乐': 'happy', '欢快': 'happy', '欣喜': 'happy', '愉悦': 'happy',
            '满意': 'happy', '满足': 'happy', '得意': 'happy', '自豪': 'happy', '骄傲': 'happy',
            
            # 悲伤类
            '悲伤': 'sad', '伤心': 'sad', '难过': 'sad', '痛苦': 'sad', '沮丧': 'sad',
            '失望': 'sad', '绝望': 'sad', '忧郁': 'sad', '郁闷': 'sad', '消沉': 'sad',
            '哀伤': 'sad', '哀愁': 'sad', '愁苦': 'sad', '悲凉': 'sad', '凄凉': 'sad',
            
            # 愤怒类
            '愤怒': 'angry', '生气': 'angry', '恼火': 'angry', '暴怒': 'angry', '狂怒': 'angry',
            '气愤': 'angry', '愤慨': 'angry', '愤恨': 'angry', '怨恨': 'angry', '仇恨': 'angry',
            '暴躁': 'angry', '急躁': 'angry', '不耐烦': 'angry', '烦躁': 'angry', '焦躁': 'angry',
            
            # 中性类
            '中性': 'neutral', '平静': 'neutral', '冷静': 'neutral', '镇定': 'neutral', '沉着': 'neutral',
            '淡然': 'neutral', '淡漠': 'neutral', '无感': 'neutral', '麻木': 'neutral', '呆滞': 'neutral',
            '面无表情': 'neutral', '平静': 'neutral', '正常': 'neutral', '一般': 'neutral', '普通': 'neutral',
            
            # 担忧类
            '担忧': 'worried', '担心': 'worried', '忧虑': 'worried', '焦虑': 'worried', '不安': 'worried',
            '紧张': 'worried', '恐惧': 'worried', '害怕': 'worried', '惊慌': 'worried', '恐慌': 'worried',
            '疑惧': 'worried', '忐忑': 'worried', '心神不宁': 'worried', '坐立不安': 'worried',
            
            # 惊讶类
            '惊讶': 'surprise', '吃惊': 'surprise', '震惊': 'surprise', '意外': 'surprise', '诧异': 'surprise',
            '惊奇': 'surprise', '惊异': 'surprise', '惊愕': 'surprise', '惊诧': 'surprise', '惊骇': 'surprise',
            '目瞪口呆': 'surprise', '瞠目结舌': 'surprise', '大吃一惊': 'surprise', '出乎意料': 'surprise'
        }
        
        self.total_samples = 0
        self.correct_predictions = 0
        self.incorrect_predictions = 0
        self.error_records = []
        
        # 数据库相关 - 不再在初始化时创建数据库
        self.current_db_path = None
        self.current_model_name = None
        
    def get_database_path(self, model_name):
        """根据模型名称获取对应的数据库路径"""
        # 将模型名称转换为安全的文件名
        safe_model_name = model_name.replace('-', '_').replace(' ', '_')
        return f"video_emotion_analysis_{safe_model_name}.db"
    
    def init_database(self, model_name):
        """初始化指定模型的数据库"""
        self.current_model_name = model_name
        self.current_db_path = self.get_database_path(model_name)
        
        try:
            conn = sqlite3.connect(self.current_db_path)
            cursor = conn.cursor()
            
            # 创建分析结果表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS video_emotion_analysis (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_filename TEXT NOT NULL,
                    frame_filename TEXT UNIQUE NOT NULL,
                    sample_id TEXT NOT NULL,
                    true_emotion TEXT NOT NULL,
                    valence REAL NOT NULL,
                    predicted_emotion TEXT NOT NULL,
                    normalized_emotion TEXT NOT NULL,
                    confidence REAL,
                    has_face BOOLEAN,
                    emotion_level REAL,
                    model_name TEXT NOT NULL,
                    analysis_time REAL,
                    match TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # 创建统计信息表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS analysis_statistics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    total_samples INTEGER NOT NULL,
                    correct_predictions INTEGER NOT NULL,
                    incorrect_predictions INTEGER NOT NULL,
                    accuracy REAL NOT NULL,
                    error_count INTEGER NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            conn.commit()
            conn.close()
            print(f"✅ 数据库初始化成功: {self.current_db_path}")
            
        except Exception as e:
            print(f"❌ 数据库初始化失败: {e}")
    
    def save_to_database(self, analysis_result):
        """保存分析结果到当前模型的数据库（如果已存在则覆盖）"""
        if not self.current_db_path:
            print("❌ 数据库未初始化")
            return False
            
        try:
            conn = sqlite3.connect(self.current_db_path)
            cursor = conn.cursor()
            
            # 使用INSERT OR REPLACE实现覆盖逻辑
            cursor.execute('''
                INSERT OR REPLACE INTO video_emotion_analysis (
                    video_filename, frame_filename, sample_id, true_emotion, valence,
                    predicted_emotion, normalized_emotion, confidence, has_face,
                    emotion_level, model_name, analysis_time, match
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                analysis_result['video_filename'],
                analysis_result['frame_filename'],
                analysis_result['sample_id'],
                analysis_result['true_emotion'],
                analysis_result['valence'],
                analysis_result['predicted_emotion'],
                analysis_result['normalized_emotion'],
                analysis_result['confidence'],
                analysis_result['has_face'],
                analysis_result['emotion_level'],
                analysis_result['model_name'],
                analysis_result['analysis_time'],
                analysis_result['match']
            ))
            
            conn.commit()
            conn.close()
            return True
            
        except Exception as e:
            print(f"❌ 保存到数据库失败: {e}")
            return False
    
    def save_statistics_to_database(self, model_name, total_samples, correct_predictions, 
                                   incorrect_predictions, accuracy, error_count):
        """保存统计信息到当前模型的数据库"""
        if not self.current_db_path:
            print("❌ 数据库未初始化")
            return False
            
        try:
            conn = sqlite3.connect(self.current_db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO analysis_statistics (
                    model_name, total_samples, correct_predictions, 
                    incorrect_predictions, accuracy, error_count
                ) VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                model_name, total_samples, correct_predictions,
                incorrect_predictions, accuracy, error_count
            ))
            
            conn.commit()
            conn.close()
            return True
            
        except Exception as e:
            print(f"❌ 保存统计信息到数据库失败: {e}")
            return False
        
    def show_model_selection(self):
        print("🎭 视频截图情绪分析模型选择")
        print("=" * 50)
        for key, (name, _) in self.models.items():
            print(f"  {key}. {name}")
        print("=" * 50)
        
        while True:
            choice = input("请选择要使用的模型 (1-5): ").strip()
            if choice in self.models:
                return choice
            else:
                print("❌ 无效选择，请输入1-5之间的数字")
    
    def get_api_key(self, model_name):
        """获取API密钥"""
        # 本地模型不需要API密钥
        if model_name == "Local-Qwen-Omni":
            print(f"✅ 本地模型 {model_name} 不需要API密钥")
            return "local_model"
            
        # 尝试从配置文件读取API密钥
        try:
            if model_name == "Zhipu":
                from config import ZHIPU_API_KEY
                if ZHIPU_API_KEY:
                    print(f"✅ 已从配置文件读取 {model_name} API密钥")
                    return ZHIPU_API_KEY
            elif model_name == "Qwen":
                from config import QWEN_API_KEY
                if QWEN_API_KEY:
                    print(f"✅ 已从配置文件读取 {model_name} API密钥")
                    return QWEN_API_KEY
            elif model_name == "Lenovo-Qwen32b":
                from config import LENOVO_QWEN_API_KEY
                if LENOVO_QWEN_API_KEY:
                    print(f"✅ 已从配置文件读取 {model_name} API密钥")
                    return LENOVO_QWEN_API_KEY
            elif model_name == "Qwen-Omni":
                from config import QWEN_API_KEY
                if QWEN_API_KEY:
                    print(f"✅ 已从配置文件读取 {model_name} API密钥")
                    return QWEN_API_KEY
        except ImportError:
            pass
        
        # 如果配置文件中没有密钥，提示用户输入
        print(f"\n🔑 请输入 {model_name} 模型的API密钥:")
        api_key = input("API Key: ").strip()
        
        if not api_key:
            print("⚠️  警告: 未输入API密钥，可能无法正常使用")
        
        return api_key
    
    def load_csv_data(self, csv_file):
        print(f"📊 正在加载CSV数据: {csv_file}")
        
        if not os.path.exists(csv_file):
            print(f"❌ CSV文件不存在: {csv_file}")
            return None
        
        data = []
        try:
            with open(csv_file, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                for row_num, row in enumerate(reader, 1):
                    # 跳过标题行
                    if row_num == 1:
                        continue
                        
                    if len(row) >= 2:
                        try:
                            sample_id = row[0].strip()  # name列
                            emotion_label = row[1].strip()  # discrete列
                            
                            # 处理valence列，如果为空或无法转换则设为0.0
                            valence = 0.0
                            if len(row) > 2 and row[2].strip():
                                try:
                                    valence = float(row[2].strip())
                                except ValueError:
                                    valence = 0.0
                            
                            data.append({
                                'sample_id': sample_id,
                                'emotion_label': emotion_label,
                                'valence': valence,
                                'row_num': row_num
                            })
                        except Exception as e:
                            print(f"⚠️  第{row_num}行数据格式错误，跳过: {e}")
                            continue
            
            print(f"✅ 成功加载 {len(data)} 条数据")
            return data
            
        except Exception as e:
            print(f"❌ 加载CSV文件失败: {e}")
            return None
    
    def find_video_frames(self, sample_id, frames_dir="track1_video_process"):
        """查找视频截图文件"""
        frame_dir = os.path.join(frames_dir, sample_id)
        if not os.path.exists(frame_dir):
            return []
        
        # 查找所有jpg文件
        frame_pattern = os.path.join(frame_dir, "*.jpg")
        frame_files = glob.glob(frame_pattern)
        
        if not frame_files:
            return []
        
        # 按文件名排序
        frame_files.sort()
        return frame_files
    
    def run_analysis(self, csv_file, model_choice, max_samples=None, frames_dir="track1_video_process"):
        """运行视频截图情绪分析"""
        print(f"🚀 开始视频截图情绪分析...")
        print(f"🤖 选择模型: {self.models[model_choice][0]}")
        print(f"📊 最大样本数: {max_samples if max_samples else '全部'}")
        print(f"📁 截图目录: {frames_dir}")
        print("=" * 60)
        
        data = self.load_csv_data(csv_file)
        if not data:
            return
        
        model_name = self.models[model_choice][0]
        api_key = self.get_api_key(model_name)
        
        # 初始化当前模型的数据库
        print(f"🗄️  初始化 {model_name} 模型数据库...")
        self.init_database(model_name)
        
        if max_samples:
            data = data[:max_samples]
            print(f"📊 限制分析样本数为: {len(data)}")
        
        # 动态导入并初始化模型
        try:
            module_name = self.models[model_choice][1]
            module = __import__(module_name)
            
            # 根据模型选择正确的类名
            if model_choice == '1':
                analyzer_class = getattr(module, 'EmotionAnalyzerZhipu')
                analyzer = analyzer_class(api_key)
            elif model_choice == '2':
                analyzer_class = getattr(module, 'EmotionAnalyzerQwen')
                analyzer = analyzer_class(api_key)
            elif model_choice == '3':
                analyzer_class = getattr(module, 'EmotionAnalyzerLenovoQwen32b')
                analyzer = analyzer_class(api_key)
            elif model_choice == '4':
                analyzer_class = getattr(module, 'EmotionAnalyzerQwenOmni')
                analyzer = analyzer_class(api_key)
            elif model_choice == '5':
                # 本地Qwen-Omni模型不需要API密钥，但可以指定模型路径
                analyzer_class = getattr(module, 'EmotionAnalyzerLocalQwenOmni')
                # 使用默认模型路径，也可以在这里指定自定义路径
                model_path = "/dfs/share-read-write/zhanggj16/models/Qwen3-Omni-30B-A3B-Instruct"
                analyzer = analyzer_class(model_path=model_path)
            else:
                raise ValueError(f"未知的模型选择: {model_choice}")
            
            print(f"✅ 成功初始化 {model_name} 模型")
        except Exception as e:
            print(f"❌ 模型初始化失败: {e}")
            import traceback
            traceback.print_exc()
            return
        
        start_time = time.time()
        
        for i, sample in enumerate(data, 1):
            sample_id = sample['sample_id']
            true_emotion = sample['emotion_label']
            valence = sample['valence']
            
            print(f"\n🔄 分析进度: {i}/{len(data)} ({i/len(data)*100:.1f}%)")
            print(f"   📸 样本ID: {sample_id}")
            print(f"   🏷️  真实标签: {true_emotion} (valence: {valence})")
            
            # 查找视频截图文件
            frame_files = self.find_video_frames(sample_id, frames_dir)
            if not frame_files:
                print(f"   ❌ 未找到视频截图文件")
                self.record_error(sample, "未找到截图文件", None)
                continue
            
            print(f"   🖼️  找到 {len(frame_files)} 个截图文件")
            
            # 分析每个截图
            for frame_file in frame_files:
                frame_filename = os.path.basename(frame_file)
                video_filename = f"{sample_id}.mp4"  # 假设视频文件名
                
                print(f"      🔍 分析截图: {frame_filename}")
                
                try:
                    # 加载图像
                    from PIL import Image
                    image = Image.open(frame_file)
                    images = [image]
                    
                    # 记录分析开始时间
                    analysis_start_time = time.time()
                    
                    # 调用模型分析
                    results = analyzer.analyze_emotion(images)
                    
                    # 记录分析结束时间
                    analysis_end_time = time.time()
                    analysis_time = analysis_end_time - analysis_start_time
                    
                    if results and len(results) > 0:
                        result = results[0]
                        predicted_emotion = result.get('emotion', 'unknown')
                        confidence = result.get('confidence', 0.0)
                        has_face = result.get('has_face', False)
                        emotion_level = result.get('emotion_level', 0.0)
                        
                        print(f"         📊 分析结果:")
                        print(f"            - 检测到人脸: {has_face}")
                        print(f"            - 预测情绪: {predicted_emotion}")
                        print(f"            - 置信度: {confidence:.3f}")
                        print(f"            - 情绪强度: {emotion_level:.3f}")
                        print(f"            - 分析耗时: {analysis_time:.3f}秒")
                        
                        # 标准化情绪标签
                        normalized_emotion = self.normalize_emotion_label(predicted_emotion)
                        print(f"            - 标准化后: {normalized_emotion}")
                        
                        # 判断预测是否正确
                        is_correct = normalized_emotion == true_emotion
                        if is_correct:
                            print(f"         ✅ 预测正确!")
                            self.correct_predictions += 1
                        else:
                            print(f"         ❌ 预测错误!")
                            print(f"            🔍 错误分析:")
                            print(f"               - 真实标签: {true_emotion}")
                            print(f"               - 预测标签: {predicted_emotion}")
                            print(f"               - 标准化后: {normalized_emotion}")
                            print(f"               - 置信度: {confidence:.3f}")
                            print(f"               - 情绪强度: {emotion_level:.3f}")
                            self.incorrect_predictions += 1
                            self.record_error(sample, predicted_emotion, normalized_emotion)
                        
                        # 保存到数据库
                        analysis_result = {
                            'video_filename': video_filename,
                            'frame_filename': frame_filename,
                            'sample_id': sample_id,
                            'true_emotion': true_emotion,
                            'valence': valence,
                            'predicted_emotion': predicted_emotion,
                            'normalized_emotion': normalized_emotion,
                            'confidence': confidence,
                            'has_face': has_face,
                            'emotion_level': emotion_level,
                            'model_name': model_name,
                            'analysis_time': analysis_time,
                            'match': "YES" if is_correct else "NO"
                        }
                        
                        if self.save_to_database(analysis_result):
                            print(f"         💾 已保存到数据库")
                        else:
                            print(f"         ❌ 保存到数据库失败")
                        
                    else:
                        print(f"         ❌ 模型返回结果为空")
                        predicted_emotion = "unknown"
                        normalized_emotion = "unknown"
                        self.incorrect_predictions += 1
                        self.record_error(sample, predicted_emotion, normalized_emotion)
                    
                except Exception as e:
                    print(f"         ❌ 图像分析失败: {e}")
                    import traceback
                    traceback.print_exc()
                    predicted_emotion = "error"
                    normalized_emotion = "error"
                    self.incorrect_predictions += 1
                    self.record_error(sample, predicted_emotion, normalized_emotion)
                
                self.total_samples += 1
                
                if self.total_samples > 0:
                    accuracy = self.correct_predictions / self.total_samples * 100
                    print(f"         📈 当前正确率: {accuracy:.2f}% ({self.correct_predictions}/{self.total_samples})")
                
                # 每个截图分析后等待一下
                time.sleep(0.5)
            
            if i < len(data):
                print("   ⏳ 等待1秒...")
                time.sleep(1)
        
        end_time = time.time()
        total_time = end_time - start_time
        
        print(f"\n🎉 视频截图情绪分析完成!")
        print("=" * 60)
        print(f"⏱️  总耗时: {total_time:.2f}秒")
        print(f"📊 总样本数: {self.total_samples}")
        print(f"✅ 正确预测: {self.correct_predictions}")
        print(f"❌ 错误预测: {self.incorrect_predictions}")
        
        if self.total_samples > 0:
            accuracy = self.correct_predictions / self.total_samples * 100
            print(f"🎯 最终正确率: {accuracy:.2f}%")
        
        # 保存统计信息到数据库
        if self.total_samples > 0:
            self.save_statistics_to_database(
                model_name, self.total_samples, self.correct_predictions,
                self.incorrect_predictions, accuracy, len(self.error_records)
            )
            print(f"💾 统计信息已保存到数据库")
        
        self.save_results(model_name)
    
    def normalize_emotion_label(self, predicted_emotion):
        if not predicted_emotion:
            return "unknown"
        
        predicted_lower = predicted_emotion.lower()
        
        # 首先尝试直接匹配英文标签
        if predicted_lower in self.emotion_mapping:
            return predicted_lower
        
        # 尝试模糊匹配英文标签
        for key, value in self.emotion_mapping.items():
            if key in predicted_lower or predicted_lower in key:
                return value
        
        # 尝试中英文映射
        if predicted_emotion in self.chinese_to_english_mapping:
            return self.chinese_to_english_mapping[predicted_emotion]
        
        # 尝试模糊匹配中文标签
        for chinese_key, english_value in self.chinese_to_english_mapping.items():
            if chinese_key in predicted_emotion or predicted_emotion in chinese_key:
                return english_value
        
        # 基于关键词的智能匹配
        if any(word in predicted_lower for word in ['happy', 'joy', 'smile', 'laugh', 'cheerful']):
            return 'happy'
        elif any(word in predicted_lower for word in ['sad', 'sorrow', 'cry', 'unhappy', 'melancholy']):
            return 'sad'
        elif any(word in predicted_lower for word in ['angry', 'mad', 'furious', 'rage', 'irritated']):
            return 'angry'
        elif any(word in predicted_lower for word in ['neutral', 'normal', 'calm', 'indifferent']):
            return 'neutral'
        elif any(word in predicted_lower for word in ['worried', 'anxious', 'concerned', 'nervous']):
            return 'worried'
        elif any(word in predicted_lower for word in ['surprise', 'shocked', 'amazed', 'astonished']):
            return 'surprise'
        
        # 如果还是无法匹配，返回unknown
        print(f"   ⚠️  无法识别的情绪标签: '{predicted_emotion}'")
        return "unknown"
    
    def record_error(self, sample, predicted_emotion, normalized_emotion):
        error_record = {
            'sample_id': sample['sample_id'],
            'true_emotion': sample['emotion_label'],
            'valence': sample['valence'],
            'predicted_emotion': predicted_emotion,
            'normalized_emotion': normalized_emotion,
            'row_num': sample['row_num'],
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        self.error_records.append(error_record)
    
    def save_results(self, model_name):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 创建result_analysis目录
        result_dir = "result_analysis"
        if not os.path.exists(result_dir):
            os.makedirs(result_dir)
            print(f"📁 创建结果目录: {result_dir}")
        
        if self.error_records:
            error_file = os.path.join(result_dir, f"video_emotion_analysis_errors_{model_name}_{timestamp}.json")
            try:
                with open(error_file, 'w', encoding='utf-8') as f:
                    json.dump(self.error_records, f, ensure_ascii=False, indent=2)
                print(f"📝 错误记录已保存: {error_file}")
            except Exception as e:
                print(f"❌ 保存错误记录失败: {e}")
        
        stats_file = os.path.join(result_dir, f"video_emotion_analysis_stats_{model_name}_{timestamp}.json")
        try:
            stats = {
                'model_name': model_name,
                'timestamp': timestamp,
                'total_samples': self.total_samples,
                'correct_predictions': self.correct_predictions,
                'incorrect_predictions': self.incorrect_predictions,
                'accuracy': self.correct_predictions / self.total_samples * 100 if self.total_samples > 0 else 0,
                'error_count': len(self.error_records)
            }
            
            with open(stats_file, 'w', encoding='utf-8') as f:
                json.dump(stats, f, ensure_ascii=False, indent=2)
            print(f"📊 统计结果已保存: {stats_file}")
            
        except Exception as e:
            print(f"❌ 保存统计结果失败: {e}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="视频截图情绪分析主控程序",
        epilog="""
使用示例:
  python video_emotion_main.py                    # 交互式选择模型
  python video_emotion_main.py -m 1              # 使用Zhipu模型
  python video_emotion_main.py -m 2 -s 100       # 使用Qwen模型，分析100个样本
  python video_emotion_main.py -m 3 -c data.csv  # 使用Lenovo-Qwen32b模型，指定CSV文件
  python video_emotion_main.py -m 1 -f ./frames  # 指定截图目录
        """
    )
    
    parser.add_argument(
        '-m', '--model', 
        type=int, 
        choices=[1, 2, 3, 4, 5],
        help='选择模型: 1=Zhipu, 2=Qwen, 3=Lenovo-Qwen32b, 4=Qwen3-omni, 5=Local-Qwen-Omni'
    )
    
    parser.add_argument(
        '-c', '--csv', 
        type=str, 
        default='track1_train_disdim.csv',
        help='CSV文件路径 (默认: track1_train_disdim.csv)'
    )
    
    parser.add_argument(
        '-s', '--samples', 
        type=int, 
        help='最大分析样本数 (默认: 全部)'
    )
    
    parser.add_argument(
        '-f', '--frames-dir', 
        type=str, 
        default='track1_video_process',
        help='视频截图目录 (默认: track1_video_process)'
    )
    
    args = parser.parse_args()
    
    controller = VideoEmotionAnalysisController()
    
    if args.model:
        model_choice = str(args.model)
        model_name = controller.models[model_choice][0]
        print(f"🤖 使用模型: {model_name}")
    else:
        model_choice = controller.show_model_selection()
        model_name = controller.models[model_choice][0]
        print(f"🤖 已选择模型: {model_name}")
    
    controller.run_analysis(args.csv, model_choice, args.samples, args.frames_dir)

if __name__ == "__main__":
    main()
