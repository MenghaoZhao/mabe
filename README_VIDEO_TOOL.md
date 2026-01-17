# 小鼠行为视频生成工具

这个工具可以根据小鼠观测数据生成视频，视频每一帧显示小鼠的身体位置以及动作，方便进行特征工程和模型分析。

## 功能特点

- 可视化小鼠的身体部位（鼻子、耳朵、尾巴等）
- 显示小鼠的动作（attack, chase, avoid等）
- 支持自定义帧范围和视频分辨率
- 支持多种帧率设置

## 安装依赖

```bash
pip install pandas numpy opencv-python matplotlib
```

## 使用方法

### 命令行使用

```bash
python generate_video.py --tracking <追踪数据路径> --annotation <注释数据路径> --output <输出视频路径>
```

### 参数说明

- `--tracking` (必需): 追踪数据的parquet文件路径
- `--annotation` (可选): 注释数据的parquet文件路径
- `--output` (可选): 输出视频文件路径，默认为 `mouse_behavior.mp4`
- `--start` (可选): 起始帧，默认为 0
- `--end` (可选): 结束帧，默认为视频总帧数
- `--fps` (可选): 帧率，默认为 30
- `--width` (可选): 视频宽度，默认为 800
- `--height` (可选): 视频高度，默认为 600
- `--no-actions` (可选): 不显示动作，只显示身体位置

### 使用示例

#### 1. 基础用法

```bash
python generate_video.py \
    --tracking train_tracking/AdaptableSnail/878123481.parquet \
    --annotation train_annotation/AdaptableSnail/878123481.parquet \
    --output output/full_video.mp4
```

#### 2. 生成特定范围的帧

```bash
python generate_video.py \
    --tracking train_tracking/AdaptableSnail/878123481.parquet \
    --annotation train_annotation/AdaptableSnail/878123481.parquet \
    --output output/range_video.mp4 \
    --start 500 \
    --end 1500
```

#### 3. 生成高分辨率视频

```bash
python generate_video.py \
    --tracking train_tracking/AdaptableSnail/878123481.parquet \
    --annotation train_annotation/AdaptableSnail/878123481.parquet \
    --output output/high_res.mp4 \
    --width 1280 \
    --height 720
```

#### 4. 只显示身体位置，不显示动作

```bash
python generate_video.py \
    --tracking train_tracking/AdaptableSnail/878123481.parquet \
    --output output/simple_video.mp4 \
    --no-actions
```

### Python脚本使用

```python
from generate_video import MouseVideoGenerator

# 创建生成器
generator = MouseVideoGenerator(
    tracking_data_path="train_tracking/AdaptableSnail/878123481.parquet",
    annotation_data_path="train_annotation/AdaptableSnail/878123481.parquet"
)

# 加载数据
generator.load_data()

# 生成视频
generator.generate_video(
    output_path="output/my_video.mp4",
    start_frame=0,
    end_frame=1000,
    fps=30,
    width=800,
    height=600,
    show_actions=True
)
```

## 输出说明

生成的视频每一帧包含：

1. **小鼠身体部位**：
   - 身体中心（大圆点，不同颜色代表不同小鼠）
   - 鼻子（绿色）
   - 左耳（蓝色）
   - 右耳（紫色）
   - 尾巴根部（黄色）
   - 尾巴中部（青色）

2. **动作标注**（如果提供了注释数据）：
   - 当前帧正在进行的动作
   - 动作涉及的agent和target小鼠
   - 动作类型（attack, chase, avoid, chaseattack）

3. **图例**：
   - 显示不同颜色代表的小鼠编号

## 数据格式要求

### 追踪数据

追踪数据parquet文件应包含以下列：
- `video_frame`: 视频帧编号
- `mouse_id`: 小鼠编号
- `bodypart`: 身体部位名称
- `x`: x坐标
- `y`: y坐标

### 注释数据

注释数据parquet文件应包含以下列：
- `start_frame`: 动作开始帧
- `stop_frame`: 动作结束帧
- `agent_id`: 动作发起者小鼠编号
- `target_id`: 动作目标小鼠编号
- `action`: 动作类型

## 常见问题

### 1. 视频生成速度慢

视频生成速度取决于帧数和分辨率。建议：
- 先使用较小的帧范围进行测试
- 降低分辨率（width和height参数）

### 2. 找不到文件

确保路径正确，注意使用正斜杠(/)或双反斜杠(\\)。

### 3. 注释数据不匹配

确保注释数据和追踪数据来自同一个视频。

## 高级用法

### 批量生成视频

```python
import os
from generate_video import MouseVideoGenerator

videos = [
    ("AdaptableSnail", "878123481"),
    ("BoisterousParrot", "402963089"),
]

for lab_id, video_id in videos:
    tracking_path = f"train_tracking/{lab_id}/{video_id}.parquet"
    annotation_path = f"train_annotation/{lab_id}/{video_id}.parquet"
    
    if os.path.exists(tracking_path):
        generator = MouseVideoGenerator(tracking_path, annotation_path)
        generator.load_data()
        generator.generate_video(
            output_path=f"output/{lab_id}_{video_id}.mp4",
            start_frame=0,
            end_frame=500
        )
```

### 结合模型预测结果

你可以将模型的预测结果也可视化：

```python
# 假设有预测结果
predictions = pd.DataFrame({
    'start_frame': [100, 200],
    'stop_frame': [150, 250],
    'agent_id': [0, 1],
    'target_id': [1, 0],
    'action': ['chase', 'avoid']
})

# 将预测结果保存为parquet
predictions.to_parquet("predictions.parquet")

# 用预测结果生成视频
generator = MouseVideoGenerator(
    tracking_data_path="train_tracking/AdaptableSnail/878123481.parquet",
    annotation_data_path="predictions.parquet"
)
```

## 许可证

本工具仅供学习和研究使用。
