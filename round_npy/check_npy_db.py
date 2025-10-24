import sqlite3
import os
import argparse
from datetime import datetime

def analyze_npy_database(input_db, max_groups=None):
    """分析npy数据库，统计准确率"""
    
    print("开始执行脚本...")
    
    # 输出数据库
    output_db = "all_models_result_npy_standard.db"
    
    print(f"检查输入数据库: {input_db}")
    if not os.path.exists(input_db):
        print(f"输入数据库不存在: {input_db}")
        return
    
    print("输入数据库存在，开始连接...")
    
    try:
        # 连接输入数据库
        input_conn = sqlite3.connect(input_db)
        input_cursor = input_conn.cursor()
        
        print(f"正在分析数据库: {input_db}")
        
        # 获取所有唯一的sample_id
        print("查询唯一sample_id...")
        input_cursor.execute("SELECT DISTINCT sample_id FROM emotion_analysis_results;")
        sample_ids = [row[0] for row in input_cursor.fetchall()]
        
        # 如果指定了max_groups，则只取前N组
        if max_groups is not None:
            sample_ids = sample_ids[:max_groups]
            print(f"限制统计组数: 前{max_groups}组")
        
        total_groups = len(sample_ids)
        print(f"总组数: {total_groups}")
        
        # 统计每组的结果
        pass_groups = 0
        fail_groups = 0
        total_frames = 0
        total_correct = 0
        
        print("开始统计每组结果...")
        for i, sample_id in enumerate(sample_ids):
            if i % 1000 == 0:
                print(f"处理进度: {i}/{total_groups}")
            
            # 获取该sample_id的所有记录
            input_cursor.execute("""
                SELECT match, true_emotion, predicted_emotion 
                FROM emotion_analysis_results 
                WHERE sample_id = ?
            """, (sample_id,))
            
            records = input_cursor.fetchall()
            total_frames += len(records)
            
            # 统计该组中match=YES和NO的记录数
            yes_count = sum(1 for record in records if record[0] == 'YES')
            no_count = sum(1 for record in records if record[0] == 'NO')
            total_correct += yes_count
            
            # 判断规则：YES数量大于NO数量即为PASS
            if yes_count >= no_count:
                pass_groups += 1
            else:
                fail_groups += 1
        
        input_conn.close()
        
        print("统计完成，计算准确率...")
        
        # 计算准确率
        frame_accuracy = (total_correct / total_frames * 100) if total_frames > 0 else 0
        group_pass_rate = (pass_groups / total_groups * 100) if total_groups > 0 else 0
        
        print(f"\n统计结果:")
        print(f"总组数: {total_groups}")
        print(f"PASS组数: {pass_groups}")
        print(f"FAIL组数: {fail_groups}")
        print(f"总帧数: {total_frames}")
        print(f"正确帧数: {total_correct}")
        print(f"帧准确率: {frame_accuracy:.2f}%")
        print(f"组通过率: {group_pass_rate:.2f}%")
        
        # 创建输出数据库
        print("创建输出数据库...")
        output_conn = sqlite3.connect(output_db)
        output_cursor = output_conn.cursor()
        
        # 创建结果表
        output_cursor.execute("""
            CREATE TABLE IF NOT EXISTS all_models_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                total_groups INTEGER NOT NULL,
                pass_groups INTEGER NOT NULL,
                fail_groups INTEGER NOT NULL,
                total_frames INTEGER NOT NULL,
                total_correct INTEGER NOT NULL,
                frame_accuracy REAL NOT NULL,
                group_pass_rate REAL NOT NULL,
                timestamp DATETIME NOT NULL
            )
        """)
        
        # 插入结果
        output_cursor.execute("""
            INSERT INTO all_models_results 
            (model_name, total_groups, pass_groups, fail_groups, total_frames, 
             total_correct, frame_accuracy, group_pass_rate, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            'Lenovo-Qwen32b', total_groups, pass_groups, fail_groups, total_frames,
            total_correct, frame_accuracy, group_pass_rate, datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        ))
        
        output_conn.commit()
        output_conn.close()
        
        print(f"\n结果已保存到: {output_db}")
        
    except Exception as e:
        print(f"分析数据库时出错: {e}")
        import traceback
        traceback.print_exc()

def main():
    parser = argparse.ArgumentParser(
        description="分析npy数据库，统计准确率 (标准规则)",
        epilog="""
使用示例:
  python check_npy_db.py database.db                    # 统计指定数据库的所有组
  python check_npy_db.py database.db --max-groups 1369  # 只统计前1369组
        """
    )
    
    parser.add_argument('database', help='要分析的数据库文件路径')
    parser.add_argument('--max-groups', type=int, help='限制统计的组数（例如：1369表示只统计前1369组）')
    
    args = parser.parse_args()
    
    print("脚本开始执行...")
    analyze_npy_database(args.database, args.max_groups)
    print("脚本执行完成")

if __name__ == "__main__":
    main()
