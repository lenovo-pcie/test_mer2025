## video_file_main.py 使用说明

直接对视频文件进行情绪分析（不提取帧）。从 `track1_train_disdim.csv` 读取样本，在 `track1_video` 目录查找对应视频并调用模型接口分析。

运行
```bash
python video_file_main.py
```

参数（均有默认值）
- -c, --csv: CSV 文件路径，默认 `track1_train_disdim.csv`
- -d, --video-dir: 视频目录，默认 `track1_video`
- -s, --samples, --num: 测试条目数（限制处理样本数量）
- -m, --model: 模型名称，默认 `lenovo-qwen32b`（当前仅支持该模型直传视频）
- --api-key: 覆盖配置文件密钥，默认从 `config.py` 读取

示例
```bash
python video_file_main.py -s 100
python video_file_main.py -m lenovo-qwen32b -c track1_train_disdim.csv -d track1_video
```

