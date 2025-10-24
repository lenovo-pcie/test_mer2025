# 本地Qwen Omni模型接口使用说明

## 概述

`emotion_analyzer_local_qwen_omni.py` 是一个基于本地Qwen3-Omni-30B-A3B-Instruct模型的情绪分析接口，支持图像和视频的情绪分析。

## 功能特点

- 支持本地模型加载，无需API调用
- 支持图像情绪分析
- 支持视频情绪分析（通过抽帧分析）
- 自动设备检测（GPU/CPU）
- 延迟加载模型，节省内存

## 安装依赖

```bash
pip install torch torchvision
pip install transformers
pip install opencv-python
pip install pillow
pip install numpy
```

## 模型准备

1. 下载Qwen3-Omni-30B-A3B-Instruct模型
2. 将模型放置在 `/dfs/share-read-write/zhanggj16/model/Qwen3-Omni-30B-A3B-Instruct` 目录下
3. 确保模型文件包含safetensors格式的权重

## 使用方法

### 基本用法

```python
from model_api.emotion_analyzer_local_qwen_omni import EmotionAnalyzerLocalQwenOmni
from PIL import Image

# 创建模型实例
analyzer = EmotionAnalyzerLocalQwenOmni()

# 分析图像
image = Image.open("path/to/image.jpg")
results = analyzer.analyze_emotion([image])

# 分析视频
result = analyzer.analyze_videofile("path/to/video.mp4")
```

### 指定模型路径

```python
# 自定义模型路径
analyzer = EmotionAnalyzerLocalQwenOmni(model_path="/path/to/your/model")
```

## API参考

### EmotionAnalyzerLocalQwenOmni

#### 构造函数

```python
EmotionAnalyzerLocalQwenOmni(model_path=None)
```

参数:
- `model_path` (str, 可选): 本地模型路径，默认为 `/dfs/share-read-write/zhanggj16/model/Qwen3-Omni-30B-A3B-Instruct`

#### 方法

##### analyze_emotion(images)

分析多张图像中的情绪

参数:
- `images` (List[PIL.Image]): PIL图像对象列表

返回:
- `List[dict]`: 每张图像的情绪分析结果，包含以下键:
  - `emotion` (str): 情绪类型 (neutral/happy/angry/sad/surprise/worried)
  - `confidence` (float): 置信度 (0.0-1.0)
  - `has_face` (bool): 是否检测到人脸
  - `emotion_level` (float): 情绪强度 (0.0-1.0)

##### analyze_videofile(video_path, model_name=None, target_fps=30, max_frames=200)

分析视频文件中的情绪

参数:
- `video_path` (str): 视频文件路径
- `model_name` (str, 可选): 覆盖使用的底层模型名（本地模型不使用此参数）
- `target_fps` (int, 可选): 抽帧速率（每秒几帧），默认30
- `max_frames` (int, 可选): 最多抽取的帧数，默认200

返回:
- `dict`: 视频的情绪分析结果，包含以下键:
  - `emotion` (str): 主要情绪类型
  - `confidence` (float): 平均置信度
  - `has_face` (bool): 是否检测到人脸
  - `emotion_level` (float): 平均情绪强度

## 测试

运行测试脚本验证接口功能：

```bash
python test_local_qwen_omni.py
```

测试脚本会自动查找项目中的测试图像和视频，并执行情绪分析。

## 性能优化

1. **GPU加速**: 如果有可用的CUDA GPU，模型会自动使用GPU加速
2. **延迟加载**: 模型只在首次使用时加载，节省初始化时间
3. **图像预处理**: 自动调整图像大小以提高处理速度
4. **批量处理**: 支持一次分析多张图像

## 注意事项

1. 模型文件较大（约30GB），确保有足够的存储空间
2. 首次加载模型需要较长时间，请耐心等待
3. 使用GPU需要足够的显存（建议16GB以上）
4. 视频分析通过抽帧实现，可能不适用于需要精确时间分析的场合

## 故障排除

### 模型加载失败

1. 检查模型路径是否正确
2. 确保模型文件完整且未损坏
3. 检查是否有足够的内存/显存

### 推理速度慢

1. 确保使用GPU加速
2. 减少输入图像的分辨率
3. 考虑使用更小的模型版本

### 结果不准确

1. 调整提示词以获得更准确的结果
2. 确保输入图像质量良好
3. 对于视频，可以增加抽帧数量以获得更全面的分析

## 与API版本的区别

| 特性 | 本地版本 | API版本 |
|------|---------|---------|
| 依赖 | 需要本地模型文件 | 需要API密钥 |
| 延迟 | 首次加载慢，后续快 | 每次请求有网络延迟 |
| 成本 | 一次性硬件成本 | 按使用量付费 |
| 隐私 | 数据本地处理 | 数据发送到云端 |
| 稳定性 | 依赖本地硬件 | 依赖网络和服务器状态 |