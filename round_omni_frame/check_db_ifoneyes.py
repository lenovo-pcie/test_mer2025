#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据库统计检查脚本
统计video_filename字段相同的记录，按组判断PASS/FAIL，计算准确率
"""

import os
import sys
import sqlite3
import argparse
from datetime import datetime
from pathlib import Path

class DatabaseChecker:
    def __init__(self):
        self.all_models_db = "all_models_result.db"
        
    def check_database(self, db_path, max_groups=None):
        """检查指定数据库"""
        print(f"🔍 开始检查数据库: {db_path}")
        if max_groups:
            print(f"📊 限制统计组数: 前 {max_groups} 组")
        print("=" * 60)
        
        if not os.path.exists(db_path):
            print(f"❌ 数据库文件不存在: {db_path}")
            return False
            
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            # 检查表是否存在
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='video_emotion_analysis'")
            if not cursor.fetchone():
                print(f"❌ 数据库 {db_path} 中没有找到 video_emotion_analysis 表")
                conn.close()
                return False
            
            # 获取模型名称
            cursor.execute("SELECT DISTINCT model_name FROM video_emotion_analysis LIMIT 1")
            model_result = cursor.fetchone()
            if not model_result:
                print(f"❌ 数据库 {db_path} 中没有找到模型名称")
                conn.close()
                return False
                
            model_name = model_result[0]
            print(f"🤖 模型名称: {model_name}")
            
            # 按video_filename分组统计
            print(f"\n📊 按video_filename分组统计:")
            cursor.execute('''
                SELECT 
                    video_filename,
                    COUNT(*) as total_frames,
                    SUM(CASE WHEN match = 'YES' THEN 1 ELSE 0 END) as yes_count,
                    SUM(CASE WHEN match = 'NO' THEN 1 ELSE 0 END) as no_count
                FROM video_emotion_analysis 
                GROUP BY video_filename
                ORDER BY video_filename
            ''')
            
            groups = cursor.fetchall()
            print(f"📁 找到 {len(groups)} 个视频组")
            
            # 如果指定了最大组数，则限制统计范围
            if max_groups and max_groups < len(groups):
                groups = groups[:max_groups]
                print(f"📊 限制统计范围: 前 {max_groups} 组")
            
            # 统计结果
            total_groups = len(groups)
            pass_groups = 0
            fail_groups = 0
            total_frames = 0
            total_correct = 0
            
            # 创建结果表
            self.create_result_table(cursor, model_name)
            
            # 处理每组数据
            for i, (video_filename, total_frames_in_group, yes_count, no_count) in enumerate(groups, 1):
                total_frames += total_frames_in_group
                total_correct += yes_count
                
                # 判断PASS/FAIL
                if yes_count > 0:
                    result = "PASS"
                    pass_groups += 1
                else:
                    result = "FAIL"
                    fail_groups += 1
                
                print(f"   {i:3d}. {video_filename}:")
                print(f"       - 总帧数: {total_frames_in_group}")
                print(f"       - YES: {yes_count}, NO: {no_count}")
                print(f"       - 结果: {result}")
                
                # 插入结果到结果表
                cursor.execute('''
                    INSERT OR REPLACE INTO video_group_results (
                        video_filename, total_frames, yes_count, no_count, 
                        result, model_name, timestamp
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    video_filename, total_frames_in_group, yes_count, no_count,
                    result, model_name, datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                ))
            
            # 计算准确率
            accuracy = (total_correct / total_frames * 100) if total_frames > 0 else 0
            pass_rate = (pass_groups / total_groups * 100) if total_groups > 0 else 0
            
            print(f"\n📈 统计结果:")
            print(f"   - 总视频组数: {total_groups}")
            print(f"   - 通过组数: {pass_groups} ({pass_rate:.2f}%)")
            print(f"   - 失败组数: {fail_groups} ({100-pass_rate:.2f}%)")
            print(f"   - 总帧数: {total_frames}")
            print(f"   - 正确帧数: {total_correct}")
            print(f"   - 帧级准确率: {accuracy:.2f}%")
            
            # 保存统计信息到结果表
            cursor.execute('''
                INSERT OR REPLACE INTO analysis_summary (
                    model_name, total_groups, pass_groups, fail_groups,
                    total_frames, total_correct, frame_accuracy, 
                    group_pass_rate, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                model_name, total_groups, pass_groups, fail_groups,
                total_frames, total_correct, accuracy, pass_rate,
                datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            ))
            
            conn.commit()
            conn.close()
            
            print(f"✅ 数据库 {db_path} 检查完成")
            
            # 保存到总结果数据库
            self.save_to_all_models_db(model_name, total_groups, pass_groups, fail_groups,
                                     total_frames, total_correct, accuracy, pass_rate)
            
            return True
            
        except Exception as e:
            print(f"❌ 检查数据库 {db_path} 时出现错误: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def create_result_table(self, cursor, model_name):
        """创建结果表"""
        # 创建视频组结果表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS video_group_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_filename TEXT UNIQUE NOT NULL,
                total_frames INTEGER NOT NULL,
                yes_count INTEGER NOT NULL,
                no_count INTEGER NOT NULL,
                result TEXT NOT NULL,
                model_name TEXT NOT NULL,
                timestamp DATETIME NOT NULL
            )
        ''')
        
        # 创建分析摘要表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS analysis_summary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT UNIQUE NOT NULL,
                total_groups INTEGER NOT NULL,
                pass_groups INTEGER NOT NULL,
                fail_groups INTEGER NOT NULL,
                total_frames INTEGER NOT NULL,
                total_correct INTEGER NOT NULL,
                frame_accuracy REAL NOT NULL,
                group_pass_rate REAL NOT NULL,
                timestamp DATETIME NOT NULL
            )
        ''')
        
        print(f"✅ 结果表创建成功")
    
    def save_to_all_models_db(self, model_name, total_groups, pass_groups, fail_groups,
                             total_frames, total_correct, frame_accuracy, group_pass_rate):
        """保存结果到总结果数据库"""
        try:
            conn = sqlite3.connect(self.all_models_db)
            cursor = conn.cursor()
            
            # 创建总结果表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS all_models_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT UNIQUE NOT NULL,
                    total_groups INTEGER NOT NULL,
                    pass_groups INTEGER NOT NULL,
                    fail_groups INTEGER NOT NULL,
                    total_frames INTEGER NOT NULL,
                    total_correct INTEGER NOT NULL,
                    frame_accuracy REAL NOT NULL,
                    group_pass_rate REAL NOT NULL,
                    timestamp DATETIME NOT NULL
                )
            ''')
            
            # 插入或更新结果
            cursor.execute('''
                INSERT OR REPLACE INTO all_models_results (
                    model_name, total_groups, pass_groups, fail_groups,
                    total_frames, total_correct, frame_accuracy, 
                    group_pass_rate, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                model_name, total_groups, pass_groups, fail_groups,
                total_frames, total_correct, frame_accuracy, group_pass_rate,
                datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            ))
            
            conn.commit()
            conn.close()
            
            print(f"💾 结果已保存到总数据库: {self.all_models_db}")
            
        except Exception as e:
            print(f"❌ 保存到总数据库失败: {e}")
    
    def show_all_models_summary(self):
        """显示所有模型的汇总结果"""
        if not os.path.exists(self.all_models_db):
            print(f"❌ 总结果数据库不存在: {self.all_models_db}")
            return
            
        try:
            conn = sqlite3.connect(self.all_models_db)
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM all_models_results ORDER BY timestamp DESC')
            results = cursor.fetchall()
            
            if not results:
                print(f"📊 总结果数据库中没有数据")
                conn.close()
                return
            
            print(f"\n📊 所有模型汇总结果:")
            print("=" * 80)
            print(f"{'模型名称':<20} {'组数':<8} {'通过':<8} {'失败':<8} {'帧数':<8} {'准确率':<10} {'通过率':<10}")
            print("-" * 80)
            
            for result in results:
                (_, model_name, total_groups, pass_groups, fail_groups,
                 total_frames, total_correct, frame_accuracy, group_pass_rate, timestamp) = result
                
                print(f"{model_name:<20} {total_groups:<8} {pass_groups:<8} {fail_groups:<8} "
                      f"{total_frames:<8} {frame_accuracy:<10.2f}% {group_pass_rate:<10.2f}%")
            
            conn.close()
            
        except Exception as e:
            print(f"❌ 读取总结果数据库失败: {e}")

def main():
    parser = argparse.ArgumentParser(
        description="数据库统计检查脚本",
        epilog="""
使用示例:
  python check_db_ifoneyes.py video_emotion_analysis_Zhipu.db                    # 检查指定数据库
  python check_db_ifoneyes.py video_emotion_analysis_Zhipu.db --max-groups 1369  # 只统计前1369组
  python check_db_ifoneyes.py --summary                                          # 显示所有模型汇总结果
        """
    )
    
    parser.add_argument('database', nargs='?', help='要检查的数据库文件路径')
    parser.add_argument('--max-groups', type=int, help='限制统计的组数（例如：1369表示只统计前1369组）')
    parser.add_argument('--summary', action='store_true', help='显示所有模型汇总结果')
    
    args = parser.parse_args()
    
    checker = DatabaseChecker()
    
    if args.summary:
        checker.show_all_models_summary()
    elif args.database:
        checker.check_database(args.database, args.max_groups)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()



