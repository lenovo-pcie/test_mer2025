#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
情绪分析主控程序
集成三个情绪分析模型接口，与CSV标签对比，计算正确率并记录错误
"""

import os
import csv
import json
import time
import sqlite3
from datetime import datetime
import sys

# 添加model_api目录到Python路径
sys.path.append('model_api')

class EmotionAnalysisController:
    def __init__(self):
        self.models = {
            '1': ('Zhipu', 'emotion_analyzer_zhipu'),
            '2': ('Qwen', 'emotion_analyzer_qwen'),
            '3': ('Lenovo-Qwen32b', 'emotion_analyzer_lenovo_qwen32b')
        }
        
        self.emotion_mapping = {
            'happy': 'happy', 'sad': 'sad', 'angry': 'angry',
            'neutral': 'neutral', 'worried': 'worried', 'surprise': 'surprise'
        }
        
        self.total_samples = 0
        self.correct_predictions = 0
        self.incorrect_predictions = 0
        self.error_records = []
        self.current_db_path = None
        
    def show_model_selection(self):
        print("🎭 情绪分析模型选择")
        print("=" * 50)
        for key, (name, _) in self.models.items():
            print(f"  {key}. {name}")
        print("=" * 50)
        
        while True:
            choice = input("请选择要使用的模型 (1-3): ").strip()
            if choice in self.models:
                return choice
            else:
                print("❌ 无效选择，请输入1-3之间的数字")
    
    def get_api_key(self, model_name):
        """获取API密钥"""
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
        except ImportError:
            pass
        
        # 如果配置文件中没有密钥，提示用户输入
        print(f"\n🔑 请输入 {model_name} 模型的API密钥:")
        api_key = input("API Key: ").strip()
        
        if not api_key:
            print("⚠️  警告: 未输入API密钥，可能无法正常使用")
        
        return api_key
    
    def init_database(self, model_name):
        """初始化数据库"""
        db_name = f"npy_emotion_analysis_{model_name}.db"
        self.current_db_path = db_name
        
        try:
            conn = sqlite3.connect(db_name)
            cursor = conn.cursor()
            
            # 创建主分析结果表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS emotion_analysis_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sample_id TEXT NOT NULL,
                    image_path TEXT,
                    true_emotion TEXT NOT NULL,
                    predicted_emotion TEXT NOT NULL,
                    normalized_emotion TEXT NOT NULL,
                    confidence REAL,
                    has_face BOOLEAN,
                    emotion_level REAL,
                    analysis_time REAL,
                    match TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    timestamp DATETIME NOT NULL
                )
            ''')
            
            # 创建错误记录表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS error_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sample_id TEXT NOT NULL,
                    image_path TEXT,
                    true_emotion TEXT NOT NULL,
                    predicted_emotion TEXT,
                    normalized_emotion TEXT,
                    error_message TEXT,
                    row_num INTEGER,
                    timestamp DATETIME NOT NULL
                )
            ''')
            
            # 创建统计摘要表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS analysis_summary (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT UNIQUE NOT NULL,
                    total_samples INTEGER NOT NULL,
                    correct_predictions INTEGER NOT NULL,
                    incorrect_predictions INTEGER NOT NULL,
                    accuracy REAL NOT NULL,
                    error_count INTEGER NOT NULL,
                    timestamp DATETIME NOT NULL
                )
            ''')
            
            conn.commit()
            conn.close()
            
            print(f"🗄️  数据库初始化成功: {db_name}")
            return True
            
        except Exception as e:
            print(f"❌ 数据库初始化失败: {e}")
            return False
    
    def save_to_database(self, sample_id, image_path, true_emotion, predicted_emotion, 
                        normalized_emotion, confidence, has_face, emotion_level, 
                        analysis_time, match, model_name):
        """保存分析结果到数据库"""
        if not self.current_db_path:
            print("❌ 数据库未初始化")
            return False
            
        try:
            conn = sqlite3.connect(self.current_db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO emotion_analysis_results (
                    sample_id, image_path, true_emotion, predicted_emotion,
                    normalized_emotion, confidence, has_face, emotion_level,
                    analysis_time, match, model_name, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                sample_id, image_path, true_emotion, predicted_emotion,
                normalized_emotion, confidence, has_face, emotion_level,
                analysis_time, match, model_name,
                datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            ))
            
            conn.commit()
            conn.close()
            return True
            
        except Exception as e:
            print(f"❌ 保存到数据库失败: {e}")
            return False
    
    def save_error_to_database(self, sample_id, image_path, true_emotion, 
                              predicted_emotion, normalized_emotion, error_message, row_num):
        """保存错误记录到数据库"""
        if not self.current_db_path:
            print("❌ 数据库未初始化")
            return False
            
        try:
            conn = sqlite3.connect(self.current_db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO error_records (
                    sample_id, image_path, true_emotion, predicted_emotion,
                    normalized_emotion, error_message, row_num, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                sample_id, image_path, true_emotion, predicted_emotion,
                normalized_emotion, error_message, row_num,
                datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            ))
            
            conn.commit()
            conn.close()
            return True
            
        except Exception as e:
            print(f"❌ 保存错误记录到数据库失败: {e}")
            return False
    
    def save_summary_to_database(self, model_name):
        """保存统计摘要到数据库"""
        if not self.current_db_path:
            print("❌ 数据库未初始化")
            return False
            
        try:
            conn = sqlite3.connect(self.current_db_path)
            cursor = conn.cursor()
            
            accuracy = self.correct_predictions / self.total_samples * 100 if self.total_samples > 0 else 0
            
            cursor.execute('''
                INSERT OR REPLACE INTO analysis_summary (
                    model_name, total_samples, correct_predictions, incorrect_predictions,
                    accuracy, error_count, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                model_name, self.total_samples, self.correct_predictions, 
                self.incorrect_predictions, accuracy, len(self.error_records),
                datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            ))
            
            conn.commit()
            conn.close()
            print(f"💾 统计摘要已保存到数据库")
            return True
            
        except Exception as e:
            print(f"❌ 保存统计摘要到数据库失败: {e}")
            return False
    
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
    
    def find_image_file(self, sample_id):
        """查找样本的图像文件，优先查找track1_data_process目录"""
        # 优先查找track1_data_process目录
        png_dir = os.path.join("..", "track1_data_process", sample_id)
        if os.path.exists(png_dir):
            # 查找所有PNG文件
            png_files = []
            for file in os.listdir(png_dir):
                if file.endswith('.png'):
                    png_files.append(os.path.join(png_dir, file))
            
            if png_files:
                # 按文件名排序，确保分析顺序一致
                png_files.sort()
                return png_files
        
        # 如果没有找到PNG文件，尝试其他可能的路径
        possible_paths = [
            #os.path.join("track1_data_process", sample_id, f"{sample_id}.png"),
            os.path.join("..", "track1_data_process", sample_id, f"{sample_id}_frame00.png"),
            #os.path.join("track1_data", sample_id, f"{sample_id}.npy")
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                return [path]  # 返回列表以保持一致性
        
        return None
    
    def run_analysis(self, csv_file, model_choice, max_samples=None):
        """运行情绪分析"""
        print(f"🚀 开始情绪分析...")
        print(f"🤖 选择模型: {self.models[model_choice][0]}")
        print(f"📊 最大样本数: {max_samples if max_samples else '全部'}")
        print("=" * 60)
        
        # 初始化数据库
        model_name = self.models[model_choice][0]
        if not self.init_database(model_name):
            print("❌ 数据库初始化失败，程序退出")
            return
        
        data = self.load_csv_data(csv_file)
        if not data:
            return
        
        model_name = self.models[model_choice][0]
        api_key = self.get_api_key(model_name)
        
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
            elif model_choice == '2':
                analyzer_class = getattr(module, 'EmotionAnalyzerQwen')
            elif model_choice == '3':
                analyzer_class = getattr(module, 'EmotionAnalyzerLenovoQwen32b')
            else:
                raise ValueError(f"未知的模型选择: {model_choice}")
            
            analyzer = analyzer_class(api_key)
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
            
            image_paths = self.find_image_file(sample_id)
            if not image_paths:
                print(f"   ❌ 未找到图像文件")
                self.record_error(sample, "未找到图像文件", None)
                continue
            
            print(f"   🖼️  找到 {len(image_paths)} 个图像文件")
            
            # 逐个分析每个图像文件
            for file_index, image_path in enumerate(image_paths):
                print(f"   📸 分析图像 {file_index + 1}/{len(image_paths)}: {os.path.basename(image_path)}")
                
                # 调用真实的模型进行分析
                try:
                    print(f"      🔍 开始分析图像...")
                    print(f"         📋 输入信息:")
                    print(f"            - 图像路径: {image_path}")
                    print(f"            - 图像大小: {self.get_image_info(image_path)}")
                    print(f"            - 模型: {model_name}")
                    print(f"            - API密钥: {'已配置' if api_key else '未配置'}")
                    
                    # 加载图像
                    from PIL import Image
                    image = Image.open(image_path)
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
                        
                        # 保存分析结果到数据库
                        match_value = "YES" if is_correct else "NO"
                        self.save_to_database(
                            sample['sample_id'], image_path, true_emotion, predicted_emotion,
                            normalized_emotion, confidence, has_face, emotion_level,
                            analysis_time, match_value, model_name
                        )
                        
                    else:
                        print(f"         ❌ 模型返回结果为空")
                        predicted_emotion = "unknown"
                        normalized_emotion = "unknown"
                        self.incorrect_predictions += 1
                        self.record_error(sample, predicted_emotion, normalized_emotion)
                        
                        # 保存错误记录到数据库
                        self.save_error_to_database(
                            sample['sample_id'], image_path, true_emotion,
                            predicted_emotion, normalized_emotion, "模型返回结果为空", sample['row_num']
                        )
                    
                except Exception as e:
                    print(f"         ❌ 图像分析失败: {e}")
                    import traceback
                    traceback.print_exc()
                    predicted_emotion = "error"
                    normalized_emotion = "error"
                    self.incorrect_predictions += 1
                    self.record_error(sample, predicted_emotion, normalized_emotion)
                    
                    # 保存错误记录到数据库
                    self.save_error_to_database(
                        sample['sample_id'], image_path, true_emotion,
                        predicted_emotion, normalized_emotion, str(e), sample['row_num']
                    )
            
            self.total_samples += 1
            
            if self.total_samples > 0:
                accuracy = self.correct_predictions / self.total_samples * 100
                print(f"   📈 当前正确率: {accuracy:.2f}% ({self.correct_predictions}/{self.total_samples})")
            
            if i < len(data):
                print("   ⏳ 等待1秒...")
                time.sleep(1)
        
        end_time = time.time()
        total_time = end_time - start_time
        
        print(f"\n🎉 情绪分析完成!")
        print("=" * 60)
        print(f"⏱️  总耗时: {total_time:.2f}秒")
        print(f"📊 总样本数: {self.total_samples}")
        print(f"✅ 正确预测: {self.correct_predictions}")
        print(f"❌ 错误预测: {self.incorrect_predictions}")
        
        if self.total_samples > 0:
            accuracy = self.correct_predictions / self.total_samples * 100
            print(f"🎯 最终正确率: {accuracy:.2f}%")
        
        # 保存统计摘要到数据库
        self.save_summary_to_database(model_name)
    
    def normalize_emotion_label(self, predicted_emotion):
        if not predicted_emotion:
            return "unknown"
        
        predicted_lower = predicted_emotion.lower()
        
        if predicted_lower in self.emotion_mapping:
            return predicted_lower
        
        for key, value in self.emotion_mapping.items():
            if key in predicted_lower or predicted_lower in key:
                return value
        
        if any(word in predicted_lower for word in ['happy', 'joy', 'smile', 'laugh']):
            return 'happy'
        elif any(word in predicted_lower for word in ['sad', 'sorrow', 'cry', 'unhappy']):
            return 'sad'
        elif any(word in predicted_lower for word in ['angry', 'mad', 'furious', 'rage']):
            return 'angry'
        elif any(word in predicted_lower for word in ['neutral', 'normal', 'calm']):
            return 'neutral'
        elif any(word in predicted_lower for word in ['worried', 'anxious', 'concerned']):
            return 'worried'
        elif any(word in predicted_lower for word in ['surprise', 'shocked', 'amazed']):
            return 'surprise'
        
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
    


    def get_image_info(self, image_path):
        """获取图像信息"""
        try:
            from PIL import Image
            with Image.open(image_path) as img:
                width, height = img.size
                mode = img.mode
                format_name = img.format
                return f"{width}x{height}, {mode}, {format_name}"
        except Exception as e:
            return f"获取失败: {e}"

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="情绪分析主控程序",
        epilog="""
使用示例:
  python emotion_main.py                    # 交互式选择模型
  python emotion_main.py -m 1              # 使用Zhipu模型
  python emotion_main.py -m 2 -s 100       # 使用Qwen模型，分析100个样本
  python emotion_main.py -m 3 -c data.csv  # 使用Lenovo-Qwen32b模型，指定CSV文件
        """
    )
    
    parser.add_argument(
        '-m', '--model', 
        type=int, 
        choices=[1, 2, 3],
        help='选择模型: 1=Zhipu, 2=Qwen, 3=Lenovo-Qwen32b'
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
    
    args = parser.parse_args()
    
    controller = EmotionAnalysisController()
    
    if args.model:
        model_choice = str(args.model)
        model_name = controller.models[model_choice][0]
        print(f"🤖 使用模型: {model_name}")
    else:
        model_choice = controller.show_model_selection()
        model_name = controller.models[model_choice][0]
        print(f"🤖 已选择模型: {model_name}")
    
    controller.run_analysis(args.csv, model_choice, args.samples)

if __name__ == "__main__":
    main() 