#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
直接对视频文件进行情绪分析的主控脚本
从track1_train_disdim.csv读取样本，在track1_video目录找到对应视频文件，
调用 Lenovo-Qwen32b 模型的 analyze_videofile() 接口进行分析。
"""

import os
import csv
import time
import argparse

from pathlib import Path

# 添加model_api目录到Python路径
import sys
sys.path.append('model_api')
sys.path.append('.')

# 复用数据库与统计逻辑
try:
    from video_emotion_main import VideoEmotionAnalysisController
except Exception as _e:
    VideoEmotionAnalysisController = None


def load_csv_data(csv_file):
    print(f"📊 正在加载CSV数据: {csv_file}")
    if not os.path.exists(csv_file):
        print(f"❌ CSV文件不存在: {csv_file}")
        return []
    data = []
    try:
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row_num, row in enumerate(reader, 1):
                if row_num == 1:
                    continue
                if len(row) >= 2:
                    name = row[0].strip()
                    label = row[1].strip()
                    valence = 0.0
                    if len(row) > 2 and row[2].strip():
                        try:
                            valence = float(row[2].strip())
                        except ValueError:
                            valence = 0.0
                    data.append({
                        'sample_id': name,
                        'emotion_label': label,
                        'valence': valence,
                        'row_num': row_num
                    })
        print(f"✅ 成功加载 {len(data)} 条数据")
    except Exception as e:
        print(f"❌ 加载CSV失败: {e}")
    return data


def get_api_key_from_config():
    try:
        from config import LENOVO_QWEN_API_KEY
        if LENOVO_QWEN_API_KEY:
            print("✅ 已从配置文件读取 Lenovo-Qwen32b API密钥")
            return LENOVO_QWEN_API_KEY
    except Exception:
        pass
    return None


def normalize_emotion_label(predicted_emotion):
    if not predicted_emotion:
        return "unknown"
    mapping = {
        'happy': 'happy', 'sad': 'sad', 'angry': 'angry',
        'neutral': 'neutral', 'worried': 'worried', 'surprise': 'surprise'
    }
    lower = str(predicted_emotion).lower()
    if lower in mapping:
        return lower
    for k, v in mapping.items():
        if k in lower:
            return v
    # 简单中文匹配
    zh = {
        '高兴': 'happy', '开心': 'happy', '快乐': 'happy', '喜悦': 'happy', '愉快': 'happy',
        '悲伤': 'sad', '伤心': 'sad', '难过': 'sad',
        '愤怒': 'angry', '生气': 'angry', '恼火': 'angry',
        '中性': 'neutral', '平静': 'neutral',
        '担忧': 'worried', '焦虑': 'worried', '不安': 'worried', '紧张': 'worried',
        '惊讶': 'surprise', '吃惊': 'surprise', '震惊': 'surprise'
    }
    for k, v in zh.items():
        if k in predicted_emotion:
            return v
    return "unknown"


def main():
    parser = argparse.ArgumentParser(
        description="直接对视频文件进行情绪分析",
        epilog='示例: python video_file_main.py -m "qwen2.5vl:7b" -s 1000 -d ../track1_video'
    )
    parser.add_argument('-c', '--csv', type=str, default='track1_train_disdim.csv', help='CSV文件路径 (默认: track1_train_disdim.csv)')
    parser.add_argument('-d', '--video-dir', type=str, default='track1_video', help='视频目录 (默认: track1_video)')
    parser.add_argument('-s', '--samples', '--num', dest='samples', type=int, help='最大分析样本数/测试条目数 (默认: 全部)')
    parser.add_argument('-m', '--model', type=str, default='qwen2.5vl:32b', help='底层模型名称（传给后端API），默认 qwen2.5vl:32b')
    parser.add_argument('--api-key', type=str, help='Lenovo-Qwen32b API密钥 (默认读取config.py)')
    parser.add_argument('-fms', '--max-frames', type=int, dest='max_frames', default=200, help='每个视频抽取的最大帧数，默认 200')
    parser.add_argument('--target-fps', type=int, dest='target_fps', default=30, help='每秒抽取的帧数，默认 30')
    args = parser.parse_args()

    data = load_csv_data(args.csv)
    if not data:
        return

    if args.samples:
        data = data[:args.samples]
        print(f"📊 限制分析样本数为: {len(data)}")

    api_key = args.api_key or get_api_key_from_config()
    if not api_key:
        print("❌ 未找到API密钥。请在 config.py 中设置 LENOVO_QWEN_API_KEY，或通过 --api-key 提供。")
        return

    # 处理模型选择（当前支持Lenovo-Qwen32b直传视频和Qwen-Omni）
    model_cli = (args.model or '').strip()
    alias_map = {
        'lenovo-qwen32b': 'qwen2.5vl:32b',
        'lenovo': 'qwen2.5vl:32b',
        'qwen2.5vl': 'qwen2.5vl:32b',
        'qwen3-omni': 'qwen3-omni-flash-2025-09-15',
        'omni': 'qwen3-omni-flash-2025-09-15'
    }
    print(f"输入的模型CLI: {model_cli}")
    resolved_model = alias_map.get(model_cli.lower(), model_cli)
    if ":7b" in resolved_model.lower():
        print(f"⚠️  提示: 选择了 {resolved_model}，部分小模型可能不支持视频直传或多模态能力。若报400，请改用 qwen2.5vl:32b。")

    # 根据模型选择初始化相应的分析器
    analyzer = None
    model_name = "Lenovo-Qwen32b"
    
    # 检查是否是Qwen-Omni模型
    if 'omni' in resolved_model.lower() or 'qwen3-omni' in resolved_model.lower():
        try:
            from model_api.emotion_analyzer_qwen_omni import EmotionAnalyzerQwenOmni
            analyzer = EmotionAnalyzerQwenOmni(api_key)
            model_name = "Qwen-Omni"
            print("✅ 成功初始化 Qwen-Omni 分析器")
        except Exception as e:
            print(f"❌ 初始化 Qwen-Omni 分析器失败: {e}")
            return
    else:
        # 默认使用Lenovo-Qwen32b
        try:
            from model_api.emotion_analyzer_lenovo_qwen32b import EmotionAnalyzerLenovoQwen32b
            analyzer = EmotionAnalyzerLenovoQwen32b(api_key)
            print("✅ 成功初始化 Lenovo-Qwen32b 分析器")
        except Exception as e:
            print(f"❌ 初始化分析器失败: {e}")
            return


    if True:
        print("args parse end")
        # return
    
    total = 0
    correct = 0
    incorrect = 0

    # 初始化数据库控制器
    controller = None
    if VideoEmotionAnalysisController is not None:
        try:
            controller = VideoEmotionAnalysisController()
            controller.init_database(model_name)
        except Exception as e:
            print(f"⚠️  数据库初始化失败，将跳过落库: {e}")
            controller = None

    start_time = time.time()

    for i, sample in enumerate(data, 1):
        sample_id = sample['sample_id']
        true_emotion = sample['emotion_label']
        valence = sample['valence']

        video_path_mp4 = os.path.join(args.video_dir, f"{sample_id}.mp4")
        video_path_mov = os.path.join(args.video_dir, f"{sample_id}.mov")
        video_path_mkv = os.path.join(args.video_dir, f"{sample_id}.mkv")

        if os.path.exists(video_path_mp4):
            video_path = video_path_mp4
        elif os.path.exists(video_path_mov):
            video_path = video_path_mov
        elif os.path.exists(video_path_mkv):
            video_path = video_path_mkv
        else:
            print(f"\n[{i}/{len(data)}] ❌ 未找到视频: {sample_id} (在 {args.video_dir})")
            continue

        print(f"\n[{i}/{len(data)}] 🔄 分析视频: {Path(video_path).name}")
        print(f"   🏷️  真实标签: {true_emotion} (valence: {valence})")

        analysis_start = time.time()
        result = analyzer.analyze_videofile(
            video_path,
            model_name=resolved_model,
            target_fps=(args.target_fps or 30),
            max_frames=(args.max_frames or 200)
        )
        analysis_time = time.time() - analysis_start

        emotion = result.get('emotion', 'unknown')
        has_face = result.get('has_face', False)
        confidence = result.get('confidence', 0.0)
        emotion_level = result.get('emotion_level', 0.0)
        norm = normalize_emotion_label(emotion)

        is_correct = (norm == true_emotion)
        total += 1
        if is_correct:
            correct += 1
            print(f"   ✅ 预测正确: {emotion} (标准化: {norm}) | ⏱️ {analysis_time:.2f}s")
        else:
            incorrect += 1
            print(f"   ❌ 预测错误: {emotion} (标准化: {norm}) | ⏱️ {analysis_time:.2f}s")
        print(f"   👤 检测到人脸: {has_face} | 置信度: {confidence}")

        # 保存结果到数据库
        if controller is not None and controller.current_db_path:
            try:
                analysis_result = {
                    'video_filename': Path(video_path).name,
                    'frame_filename': Path(video_path).name,  # 复用字段，确保唯一
                    'sample_id': sample_id,
                    'true_emotion': true_emotion,
                    'valence': valence,
                    'predicted_emotion': emotion,
                    'normalized_emotion': norm,
                    'confidence': confidence,
                    'has_face': has_face,
                    'emotion_level': emotion_level,
                    'model_name': model_name,
                    'analysis_time': analysis_time,
                    'match': "YES" if is_correct else "NO"
                }
                controller.save_to_database(analysis_result)
                if not is_correct:
                    controller.record_error({
                        'sample_id': sample_id,
                        'emotion_label': true_emotion,
                        'valence': valence,
                        'row_num': sample.get('row_num', -1)
                    }, emotion, norm)
                # 同步计数供最终统计
                controller.total_samples = total
                controller.correct_predictions = correct
                controller.incorrect_predictions = incorrect
            except Exception as e:
                print(f"   ⚠️  保存数据库失败: {e}")

        if total > 0:
            acc = correct / total * 100
            print(f"   📈 当前正确率: {acc:.2f}% ({correct}/{total})")

        time.sleep(0.2)

    elapsed = time.time() - start_time
    print("\n🎉 视频情绪分析完成")
    print("=" * 60)
    print(f"⏱️  总耗时: {elapsed:.2f}秒")
    print(f"📊 总样本数: {total}")
    print(f"✅ 正确预测: {correct}")
    print(f"❌ 错误预测: {incorrect}")
    if total > 0:
        final_acc = correct/total*100
        print(f"🎯 最终正确率: {final_acc:.2f}%")

    # 仅保存统计到数据库（不生成JSON文件）
    if controller is not None and controller.current_db_path and total > 0:
        try:
            controller.save_statistics_to_database(
                model_name,
                total,
                correct,
                incorrect,
                final_acc if total > 0 else 0,
                len(controller.error_records)
            )
            print("💾 统计信息已保存到数据库（未生成JSON文件）")
        except Exception as e:
            print(f"⚠️  保存统计失败: {e}")


if __name__ == "__main__":
    main()


