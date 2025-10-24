# round_npy 脚本使用说明

## 脚本概述
`round_npy` 目录下包含两个用于分析npy数据库的脚本，它们使用不同的判断规则来统计准确率，现在支持通过命令行指定数据库文件。

## 脚本列表

### 1. check_npy_db_ifoneyes.py
- **判断规则**: 至少有一条记录的 `match` 字段是 "YES"，则该组为 PASS
- **输出数据库**: `all_models_result_npy.db`
- **使用方式**: 
  ```bash
  python check_npy_db_ifoneyes.py database.db                    # 统计指定数据库的所有组
  python check_npy_db_ifoneyes.py database.db --max-groups 1369  # 只统计前1369组
  ```

### 2. check_npy_db.py
- **判断规则**: 同组记录的 `match` 字段是 "YES" 大于等于 "NO" 数量，则该组为 PASS
- **输出数据库**: `all_models_result_npy_standard.db`
- **使用方式**: 
  ```bash
  python check_npy_db.py database.db                    # 统计指定数据库的所有组
  python check_npy_db.py database.db --max-groups 1369  # 只统计前1369组
  ```

## 命令行参数

### 必需参数
- `database`: 要分析的数据库文件路径

### 可选参数
- `--max-groups`: 限制统计的组数（例如：1369表示只统计前1369组）

## 判断规则差异

### ifoneyes规则 (宽松)
```
if yes_count > 0:  # 只要有YES就算PASS
    pass_groups += 1
else:
    fail_groups += 1
```

### 标准规则 (严格)
```
if yes_count >= no_count:  # YES数量大于等于NO数量
    pass_groups += 1
else:
    fail_groups += 1
```

## 输出数据库结构

两个脚本都会创建相同结构的输出数据库，包含以下字段：
- `id`: 主键
- `model_name`: 模型名称
- `total_groups`: 总组数
- `pass_groups`: PASS组数
- `fail_groups`: FAIL组数
- `total_frames`: 总帧数
- `total_correct`: 正确帧数
- `frame_accuracy`: 帧准确率
- `group_pass_rate`: 组通过率
- `timestamp`: 时间戳

## 使用示例

### 分析完整数据库
```bash
# 使用ifoneyes规则
python round_npy/check_npy_db_ifoneyes.py npy_emotion_analysis_Lenovo-Qwen32b.db

# 使用标准规则
python round_npy/check_npy_db.py npy_emotion_analysis_Lenovo-Qwen32b.db
```

### 限制统计组数
```bash
# 只统计前1000组
python round_npy/check_npy_db_ifoneyes.py npy_emotion_analysis_Lenovo-Qwen32b.db --max-groups 1000

# 只统计前1369组
python round_npy/check_npy_db.py npy_emotion_analysis_Lenovo-Qwen32b.db --max-groups 1369
```

## 注意事项

- 确保指定的数据库文件存在
- 数据库必须包含 `emotion_analysis_results` 表
- 表必须包含 `sample_id` 和 `match` 字段
- 脚本会自动创建输出数据库
- 结果会覆盖已存在的输出数据库

## 错误处理

- 如果数据库文件不存在，脚本会显示错误信息并退出
- 如果数据库结构不正确，脚本会显示相应的错误信息
- 所有错误都会记录到控制台输出中


