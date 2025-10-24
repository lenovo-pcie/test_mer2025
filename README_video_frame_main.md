# 视频截图情绪分析工具 (video_frame_main.py)

## 功能说明

`video_frame_main.py` 是一个用于对视频截图进行情绪分析的主控程序。该工具会分析 `track1_video_process` 目录下的视频截图，与 CSV 标签进行对比，并将分析结果保存到数据库中。

### 主要特性

- 支持多种情绪分析模型（Zhipu、Qwen、Lenovo-Qwen32b、Qwen-Omni）
- 自动从 CSV 文件加载样本数据和真实标签
- 分析视频截图并预测情绪类别
- 将分析结果保存到 SQLite 数据库
- 生成详细的统计报告和错误记录
- 支持命令行参数配置

## 使用方法

### 基本用法

```bash
# 交互式选择模型
python video_frame_main.py

# 使用指定模型（1=Zhipu, 2=Qwen, 3=Lenovo-Qwen32b, 4=Qwen-Omni）
python video_frame_main.py -m 4

# 限制分析样本数量
python video_frame_main.py -m 4 -s 100

# 指定CSV文件和截图目录
python video_frame_main.py -m 4 -s 3 -c track1_train_disdim.csv -f track1_video_process
python video_frame_main.py -m 4 -s 1000 -c ../track1_train_disdim.csv -f ../track1_video_process
```

### 命令行参数

| 参数 | 简写 | 类型 | 默认值 | 说明 |
|------|------|------|--------|------|
| `--model` | `-m` | int | 无 | 选择模型: 1=Zhipu, 2=Qwen, 3=Lenovo-Qwen32b, 4=Qwen-Omni |
| `--csv` | `-c` | string | `track1_train_disdim.csv` | CSV文件路径 |
| `--samples` | `-s` | int | 无 | 最大分析样本数 |
| `--frames-dir` | `-f` | string | `track1_video_process` | 视频截图目录 |

### 使用示例

```bash
# 使用Qwen-Omni模型分析所有样本
python video_frame_main.py -m 4

# 使用Qwen模型分析前50个样本
python video_frame_main.py -m 2 -s 50

# 使用Zhipu模型，指定自定义CSV文件和截图目录
python video_frame_main.py -m 1 -c custom_data.csv -f custom_frames

# 交互式选择模型
python video_frame_main.py
```

## 数据结构

### 输入数据

1. **CSV文件** (`track1_train_disdim.csv`):
   - `name`: 样本ID（对应视频文件名）
   - `discrete`: 真实情绪标签（happy, sad, angry, neutral, worried, surprise）
   - `valence`: 情绪效价值

2. **视频截图目录** (`track1_video_process/`):
   ```
   track1_video_process/
   ├── sample_00000005/
   │   ├── sample_00000005_000.jpg
   │   ├── sample_00000005_005.jpg
   │   └── ...
   ├── sample_00000141/
   │   ├── sample_00000141_000.jpg
   │   ├── sample_00000141_005.jpg
   │   └── ...
   └── ...
   ```

### 输出数据

1. **数据库文件**:
   - `video_emotion_analysis_{ModelName}.db`: 包含详细分析结果和统计信息

2. **JSON报告** (`result_analysis/`):
   - `video_emotion_analysis_errors_{ModelName}_{Timestamp}.json`: 错误记录
   - `video_emotion_analysis_stats_{ModelName}_{Timestamp}.json`: 统计结果

## 支持的模型

| 模型编号 | 模型名称 | 模型标识符 | API密钥配置 |
|----------|----------|------------|-------------|
| 1 | Zhipu | emotion_analyzer_zhipu | `ZHIPU_API_KEY` |
| 2 | Qwen | emotion_analyzer_qwen | `QWEN_API_KEY` |
| 3 | Lenovo-Qwen32b | emotion_analyzer_lenovo_qwen32b | `LENOVO_QWEN_API_KEY` |
| 4 | Qwen-Omni | emotion_analyzer_qwen_omni | `QWEN_API_KEY` |

## 配置要求

### API密钥配置

在 `config.py` 文件中配置各模型的API密钥：

```python
# Zhipu AI API密钥
ZHIPU_API_KEY = "your_zhipu_api_key"

# Qwen API密钥
QWEN_API_KEY = "your_qwen_api_key"

# Lenovo-Qwen32b API密钥
LENOVO_QWEN_API_KEY = "your_lenovo_qwen_api_key"
```

### 依赖库

- Python 3.x
- dashscope
- PIL (Pillow)
- OpenCV (cv2)
- SQLite3
- 其他标准库：os, csv, json, time, sys, glob, pathlib, argparse

安装依赖：
```bash
pip install dashscope pillow opencv-python
```

## 工作流程

1. **数据准备**:
   - 使用 `get_frame_from_video.py` 从视频文件中提取帧
   - 确保 CSV 文件和视频截图目录结构正确

2. **模型选择**:
   - 通过命令行参数或交互式选择模型
   - 程序自动加载对应的情绪分析器

3. **情绪分析**:
   - 读取 CSV 文件获取样本信息和真实标签
   - 遍历每个样本，查找对应的视频截图
   - 调用选定模型的 API 进行情绪分析
   - 标准化预测结果并与真实标签对比

4. **结果保存**:
   - 将详细分析结果保存到 SQLite 数据库
   - 生成统计报告和错误记录 JSON 文件

## 数据库结构

### 视频情绪分析表 (video_emotion_analysis)

| 字段名 | 类型 | 说明 |
|--------|------|------|
| id | INTEGER | 主键 |
| video_filename | TEXT | 视频文件名 |
| frame_filename | TEXT | 帧文件名 |
| sample_id | TEXT | 样本ID |
| true_emotion | TEXT | 真实情绪标签 |
| valence | REAL | 情绪效价值 |
| predicted_emotion | TEXT | 预测情绪 |
| normalized_emotion | TEXT | 标准化情绪 |
| confidence | REAL | 置信度 |
| has_face | BOOLEAN | 是否检测到人脸 |
| emotion_level | REAL | 情绪强度 |
| model_name | TEXT | 模型名称 |
| analysis_time | REAL | 分析耗时 |
| match | TEXT | 是否匹配 |
| timestamp | DATETIME | 时间戳 |

### 统计信息表 (analysis_statistics)

| 字段名 | 类型 | 说明 |
|--------|------|------|
| id | INTEGER | 主键 |
| model_name | TEXT | 模型名称 |
| total_samples | INTEGER | 总样本数 |
| correct_predictions | INTEGER | 正确预测数 |
| incorrect_predictions | INTEGER | 错误预测数 |
| accuracy | REAL | 准确率 |
| error_count | INTEGER | 错误数量 |
| timestamp | DATETIME | 时间戳 |

## 注意事项

1. 确保已正确配置各模型的 API 密钥
2. 确保 `track1_video_process` 目录中包含视频截图文件
3. 确保 CSV 文件格式正确且路径正确
4. 某些模型可能需要网络连接才能正常工作
5. 分析过程可能需要较长时间，取决于样本数量和模型响应速度
6. 程序会自动创建 `result_analysis` 目录用于保存结果文件

## 故障排除

1. **API密钥错误**: 检查 `config.py` 中的 API 密钥配置是否正确
2. **文件未找到**: 确保 CSV 文件和视频截图目录存在且路径正确
3. **模型初始化失败**: 检查是否已安装必要的依赖库
4. **网络连接问题**: 确保网络连接正常，API 服务可访问
5. **数据库错误**: 检查是否有写入权限，磁盘空间是否充足

## 相关工具

- `get_frame_from_video.py`: 从视频文件中提取帧
- `video_file_main.py`: 直接对视频文件进行情绪分析
- `config.py`: 配置文件，存储API密钥