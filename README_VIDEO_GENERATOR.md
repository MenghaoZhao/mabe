# 小鼠行为视频生成工具

这个工具可以将小鼠的跟踪数据和标注数据转换为可视化视频，方便分析小鼠的行为模式。

## 功能特性

- 🎥 **可视化小鼠位置**: 将原始坐标数据转换为视频帧，显示每只小鼠的身体部位
- 🔗 **身体部位连接**: 绘制小鼠身体部位之间的连接线，形成完整的身体结构
- 🎯 **动作标签显示**: 在视频中实时显示当前帧中小鼠正在进行的动作
- 🎨 **多色区分**: 使用不同颜色区分不同的小鼠
- ⚡ **灵活配置**: 支持自定义视频尺寸、帧率、帧范围等参数
- 📊 **进度显示**: 实时显示视频生成进度

## 安装依赖

在使用之前，需要安装以下Python库：

```bash
pip install pandas numpy opencv-python tqdm pyarrow
```

## 数据结构

工具需要以下两种数据文件：

### 1. 跟踪数据 (Tracking Data)
位置: `train_tracking/{lab_id}/{video_id}.parquet`

数据结构：
- `video_frame`: 视频帧号
- `mouse_id`: 小鼠ID
- `bodypart`: 身体部位名称
- `x`: X坐标
- `y`: Y坐标

### 2. 标注数据 (Annotation Data)
位置: `train_annotation/{lab_id}/{video_id}.parquet` (可选)

数据结构：
- `agent_id`: 执行动作的小鼠ID
- `target_id`: 动作目标的小鼠ID
- `action`: 动作类型
- `start_frame`: 动作开始帧
- `stop_frame`: 动作结束帧

## 使用方法

### 方法一：使用命令行工具

1. **列出可用数据集**:
   ```bash
   python run_video_generator.py --list
   ```

2. **生成视频**:
   ```bash
   python run_video_generator.py --lab-id AdaptableSnail --video-id 1643942986
   ```

3. **自定义参数**:
   ```bash
   python run_video_generator.py \
       --lab-id AdaptableSnail \
       --video-id 1643942986 \
       --output my_video.mp4 \
       --start-frame 0 \
       --end-frame 1000 \
       --max-frames 500 \
       --width 1920 \
       --height 1080 \
       --fps 24
   ```

### 方法二：在Python脚本中使用

```python
from create_mouse_video import MouseVideoGenerator

# 创建视频生成器
generator = MouseVideoGenerator(
    lab_id="AdaptableSnail",
    video_id=1643942986,
    output_path="mouse_behavior_video.mp4"
)

# 自定义视频参数
generator.video_width = 1280
generator.video_height = 720
generator.frame_rate = 30

# 生成视频（前1000帧）
generator.generate_video(max_frames=1000)
```

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--lab-id`, `-L` | 实验室ID | 必填 |
| `--video-id`, `-V` | 视频ID | 必填 |
| `--output`, `-o` | 输出视频文件名 | mouse_behavior_output.mp4 |
| `--start-frame`, `-s` | 开始帧 | 第一帧 |
| `--end-frame`, `-e` | 结束帧 | 最后一帧 |
| `--max-frames`, `-m` | 最大帧数 | 无限制 |
| `--width`, `-W` | 视频宽度 | 1280 |
| `--height`, `-H` | 视频高度 | 720 |
| `--fps`, `-f` | 视频帧率 | 30 |
| `--list`, `-l` | 列出可用数据集 | - |

## 输出视频说明

生成的视频包含以下元素：

1. **小鼠身体部位**: 用不同颜色的点表示每只小鼠的各个身体部位
2. **连接线**: 连接相关的身体部位，形成小鼠的轮廓
3. **标签**: 
   - 身体部位名称（如：nose, ear_left等）
   - 小鼠ID（如：Mouse 1, Mouse 2等）
   - 当前帧号
4. **动作信息**: 如果有标注数据，会在视频顶部显示当前正在进行的动作

## 身体部位说明

工具支持以下身体部位（根据数据自动检测）：
- `body_center`: 身体中心
- `ear_left`: 左耳
- `ear_right`: 右耳
- `nose`: 鼻子
- `tail_base`: 尾根
- `tail_midpoint`: 尾中点
- `tail_tip`: 尾尖
- `lateral_left`: 左侧
- `lateral_right`: 右侧
- `headpiece_*`: 头部设备相关部位

## 示例

以下是一个完整的使用示例：

```python
# 导入视频生成器
from create_mouse_video import MouseVideoGenerator

# 配置参数
lab_id = "AdaptableSnail"
video_id = 1643942986
output_path = "mouse_behavior_demo.mp4"

# 创建生成器实例
generator = MouseVideoGenerator(lab_id, video_id, output_path)

# 生成视频（只生成前500帧用于快速预览）
generator.generate_video(max_frames=500)

print(f"视频已生成: {output_path}")
```

## 注意事项

1. **数据路径**: 确保跟踪数据和标注数据位于正确的目录结构中
2. **性能**: 生成较长的视频可能需要较多的时间和内存
3. **标注数据**: 标注数据是可选的，如果不存在，视频将只显示小鼠位置而不显示动作
4. **坐标范围**: 工具会自动归一化坐标到视频尺寸范围内

## 故障排除

1. **文件不存在错误**: 检查 `--lab-id` 和 `--video-id` 参数是否正确，确保数据文件存在
2. **依赖错误**: 确保已安装所有必要的Python库
3. **视频无法播放**: 尝试使用不同的视频播放器，或检查输出路径是否有写入权限

## 许可证

MIT License