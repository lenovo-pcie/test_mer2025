# convert_all_png.py 集成版使用说明

## 功能概述

`convert_all_png.py` 是一个批量转换脚本，用于将 `track1_data` 目录下所有子目录中的 `.npy` 文件转换为 PNG 图片。现在集成了多种帧保存模式和网格图控制功能。

## 集成功能特性

### 1. 多种帧保存模式
- **前5帧模式** (`first5`): 保存视频序列的前5帧（默认）
- **每5帧模式** (`every5`): 每5帧保存一帧，适合长视频序列
- **所有帧模式** (`all`): 保存所有帧，适合短视频序列

### 2. 网格图控制
- **生成网格图** (`--grid`): 创建包含所有帧的网格图（默认）
- **不生成网格图** (`--no-grid`): 跳过网格图生成，提高处理速度

### 3. 帧数限制
- **帧数控制** (`-f, --frames`): 限制每个视频保存的最大帧数
- **特殊值0**: 不保存单独帧，只保存网格图（如果启用）

## 命令行参数

### 基本参数

- `-f, --frames <数量>`: 每个视频最多保存的帧数
  - 默认值：`None`（保存所有帧）
  - 设置为 `0`：不保存单独帧，只保存网格图（如果启用）

### 帧保存模式参数

- `--mode`: 选择帧保存模式
  - `first5`: 保存前5帧（默认）
  - `every5`: 每5帧保存一帧
  - `all`: 保存所有帧

### 网格图控制参数

- `--grid`: 显式启用网格图生成（默认行为）
- `--no-grid`: 禁用网格图生成

## 使用示例

### 基本用法

```bash
# 默认行为：保存前5帧，生成网格图
python convert_all_png.py

# 保存前5帧，不生成网格图
python convert_all_png.py --no-grid

# 每5帧保存一帧，生成网格图
python convert_all_png.py --mode every5

# 每5帧保存一帧，不生成网格图
python convert_all_png.py --mode every5 --no-grid
```

### 帧数控制

```bash
# 每个视频最多保存10帧，前5帧模式
python convert_all_png.py -f 10

# 每个视频最多保存10帧，每5帧模式
python convert_all_png.py -f 10 --mode every5

# 每个视频最多保存10帧，所有帧模式
python convert_all_png.py -f 10 --mode all
```

### 特殊用法

```bash
# 只保存网格图，不保存单独帧
python convert_all_png.py -f 0 --grid

# 不保存网格图，不保存单独帧
python convert_all_png.py -f 0 --no-grid

# 每5帧保存一帧，不生成网格图（推荐长视频）
python convert_all_png.py --mode every5 --no-grid
```

## 帧保存模式详解

### 前5帧模式 (`first5`)
- **适合**: 快速预览、短视频序列、测试用途
- **特点**: 只保存前5帧，处理速度快
- **输出**: `sample_frame00.png`, `sample_frame01.png`, ..., `sample_frame04.png`

### 每5帧模式 (`every5`)
- **适合**: 长视频序列、需要均匀采样、节省存储空间
- **特点**: 每5帧保存一帧，覆盖整个视频序列
- **输出**: `sample_frame00.png`, `sample_frame05.png`, `sample_frame10.png`, ...
- **优势**: 对于100帧视频，只保存20帧，节省80%存储空间

### 所有帧模式 (`all`)
- **适合**: 短视频序列、需要完整帧序列、分析用途
- **特点**: 保存所有帧，完整性最高
- **输出**: `sample_frame00.png`, `sample_frame01.png`, ..., `sample_frameXX.png`

## 输出文件说明

### 主要输出文件

- `{文件名}.png`: 主要输出文件（第一帧或重塑后的图像）

### 帧序列文件

根据选择的模式生成不同的帧文件：
- `{文件名}_frame00.png`: 第0帧
- `{文件名}_frame01.png`: 第1帧
- `{文件名}_frame05.png`: 第5帧（每5帧模式）
- `{文件名}_frame10.png`: 第10帧（每5帧模式）
- ...

### 网格图文件

当启用网格图生成时，对于4D视频数据会生成：
- `{文件名}_all_frames_grid.png`: 包含所有帧的网格图

## 性能建议

### 长视频序列处理
```bash
# 推荐：每5帧模式 + 不生成网格图
python convert_all_png.py --mode every5 --no-grid
```

### 短视频序列处理
```bash
# 推荐：所有帧模式 + 生成网格图
python convert_all_png.py --mode all --grid
```

### 快速预览
```bash
# 推荐：前5帧模式 + 不生成网格图
python convert_all_png.py --mode first5 --no-grid
```

## 组合使用策略

### 策略1：长视频批量处理
```bash
# 每5帧保存一帧，不生成网格图，提高处理速度
python convert_all_png.py --mode every5 --no-grid
```

### 策略2：短视频完整分析
```bash
# 保存所有帧，生成网格图，完整分析
python convert_all_png.py --mode all --grid
```

### 策略3：快速预览测试
```bash
# 保存前5帧，不生成网格图，快速测试
python convert_all_png.py --mode first5 --no-grid
```

## 注意事项

1. **帧保存模式优先级**: `--mode` 参数会覆盖 `-f/--frames` 的帧数限制
2. **网格图控制**: 网格图选项只对4D视频数据有效
3. **存储空间**: 每5帧模式可以显著减少输出文件数量
4. **处理速度**: 禁用网格图可以显著提高处理速度
5. **向后兼容**: 默认行为保持不变（前5帧模式 + 生成网格图）

## 错误处理

脚本包含完善的错误处理机制：
- 文件不存在检查
- 数据加载异常处理
- 图像保存失败重试
- 网格图创建失败降级
- 详细的进度和状态提示
- 帧保存模式验证

## 升级说明

### 新增功能
- ✅ 多种帧保存模式选择
- ✅ 每5帧保存一帧功能
- ✅ 网格图生成控制
- ✅ 智能帧索引命名

### 保持兼容
- ✅ 默认行为不变
- ✅ 现有参数继续有效
- ✅ 输出格式保持一致
- ✅ 错误处理机制完善 