import pandas as pd
import os

# 读取追踪文件
tracking_file = r'h:\kaggle\MABe-mouse-behavior-detection\train_tracking\BoisterousParrot\402963089.parquet'

# 检查文件是否存在
if not os.path.exists(tracking_file):
    print(f"文件不存在: {tracking_file}")
else:
    try:
        df = pd.read_parquet(tracking_file)
        print("追踪数据前5行:")
        print(df.head())
        print("\n追踪数据列名:")
        print(df.columns.tolist())
        print("\n视频帧范围:")
        print(f"最小帧: {df['video_frame'].min()}")
        print(f"最大帧: {df['video_frame'].max()}")
        print("\n身体部位列表:")
        body_parts = [col.split('_')[0] for col in df.columns if col.endswith('_x')]
        print(body_parts)
    except Exception as e:
        print(f"读取文件失败: {e}")
        import traceback
        traceback.print_exc()