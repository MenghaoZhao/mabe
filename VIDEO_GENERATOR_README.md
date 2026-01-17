# 小鼠行为可视化视频生成器

这个工具可以根据小鼠观测数据生成可视化视频，方便你观察小鼠的身体位置变化和动作，从而帮助制作更多的特征。

## 功能特性

- ✨ 可视化小鼠的身体部位（nose, body_center, tail_base, ears, paws等）
- 🏷️ 显示小鼠ID和当前动作
- 🎨 不同身体部位和动作使用不同颜色区分
- ⚡ 可自定义视频片段范围和帧率
- 📦 支持批量生成多个视频

## 安装依赖

```bash
pip install pandas numpy opencv-python tqdm
```

## 使用方法

### 方法1：使用Jupyter Notebook（推荐）

打开 `video_generator_demo.ipynb` 查看详细的使用示例和说明。

### 方法2：直接运行Python脚本

```python
from video_generator import MouseVideoGenerator

# 创建生成器
generator = MouseVideoGenerator(root_path='./')

# 生成视频
lab_id = 'AdaptableSnail'
video_id = 878123481

generator.generate_video(
    lab_id=lab_id,
    video_id=video_id,
    output_path=f'output/{lab_id}_{video_id}_preview.mp4',
    start_frame=0,
    end_frame=100,  # 只生成前100帧
    fps=10
)
```

## 视频输出说明

### 身体部位颜色

| 身体部位 | 颜色 |
|---------|------|
| body_center | 绿色 |
| nose | 红色 |
| tail_base | 蓝色 |
| ear_left | 青色 |
| ear_right | 品红 |
| forepaw_left | 黄色 |
| forepaw_right | 紫色 |

### 动作颜色

| 动作类型 | 颜色 |
|---------|------|
| avoid | 红色 |
| attack | 蓝色 |
| chase | 黄色 |
| mount | 品红 |
| sniff | 绿色 |

### 视频内容

- 每个小鼠用不同颜色的点表示身体部位
- 绿线连接nose-body_center-tail_base表示身体朝向
- 左上角显示当前帧的动作信息（如果有注释）
- 每个小鼠有ID标签显示

## 自定义参数

你可以修改 `video_generator.py` 中的以下参数来自定义可视化效果：

```python
# 修改身体部位颜色
generator.bodypart_colors['nose'] = (0, 255, 0)  # 将nose改为绿色

# 修改动作颜色
generator.action_colors['attack'] = (255, 0, 0)  # 将attack改为红色

# 修改视频帧率
fps = 20  # 更高的帧率更流畅但文件更大
```

## 注意事项

1. 首次运行建议先生成短片段（如100帧）测试效果
2. 生成较长的视频可能需要较多时间和内存
3. 确保train_tracking和train_annotation目录存在
4. 输出视频保存在output/目录下

## 文件结构

```
├── video_generator.py      # 核心视频生成类
├── video_generator_demo.ipynb  # 使用示例
├── VIDEO_GENERATOR_README.md   # 说明文档
├── output/                 # 视频输出目录
├── train_tracking/         # 跟踪数据目录
└── train_annotation/       # 注释数据目录
```

## 示例输出

运行demo后，你将在output/目录下看到生成的视频文件，例如：
- `AdaptableSnail_878123481_preview.mp4` - 前100帧预览
- `AdaptableSnail_878123481_segment.mp4` - 1000-2000帧片段

通过观察这些视频，你可以：
1. 了解小鼠的运动模式
2. 发现身体部位之间的空间关系
3. 观察动作发生时的身体姿态变化
4. 为特征工程提供灵感

祝你使用愉快！🐀🎥
