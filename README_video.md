# 视频帧提取工具

## 功能说明

`get_frame_from_video.py` 是一个用于从视频文件中提取帧的Python脚本。

- 从 `track1_video` 目录下的 `.mp4` 文件中提取帧
- 每5帧提取一帧（可配置）
- 最多提取6帧（可配置）
- 保存到 `track1_video_process` 对应的文件名目录中

## 使用方法

### 基本用法
```bash
python get_frame_from_video.py
```

### 自定义参数
```bash
# 每10帧提取一帧，最多提取8帧
python get_frame_from_video.py --interval 5 --max-frames 5

# 指定输入和输出目录
python get_frame_from_video.py --input-dir ./videos --output-dir ./frames
```

python get_frame_from_video.py --interval 5 --max-frames 5 --input-dir ../track1_video --output-dir ../track1_video_process
python video_emotion_main.py --frames-dir ../track1_video_process
## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input-dir` | `./track1_video` | 输入视频目录 |
| `--output-dir` | `./track1_video_process` | 输出帧目录 |
| `--interval` | `5` | 帧间隔，每几帧提取一帧 |
| `--max-frames` | `6` | 最大提取帧数 |

## 输出结构

```
track1_video_process/
├── sample_00000005/
│   ├── sample_00000005_000.jpg
│   ├── sample_00000005_005.jpg
│   ├── sample_00000005_010.jpg
│   └── ...
├── sample_00000141/
│   ├── sample_00000141_000.jpg
│   ├── sample_00000141_005.jpg
│   └── ...
└── ...
```

## 依赖要求

- Python 3.x
- OpenCV (`cv2`)
- 其他标准库：`os`, `glob`, `pathlib`, `argparse`

## 注意事项

- 确保输入目录存在且包含 `.mp4` 文件
- 输出目录会自动创建
- 支持递归搜索子目录中的视频文件
