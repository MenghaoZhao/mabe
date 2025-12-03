import pandas as pd
import os

# 读取标注文件
annotation_file = r'h:\kaggle\MABe-mouse-behavior-detection\train_annotation\BoisterousParrot\402963089.parquet'

# 检查文件是否存在
if not os.path.exists(annotation_file):
    print(f"文件不存在: {annotation_file}")
else:
    try:
        df = pd.read_parquet(annotation_file)
        print("标注数据前5行:")
        print(df.head())
        print("\n标注数据列名:")
        print(df.columns.tolist())
        if 'behavior' in df.columns:
            print("\n动作标签唯一值:")
            print(df['behavior'].unique())
        print("\n视频帧范围:")
        print(f"最小帧: {df['video_frame'].min()}")
        print(f"最大帧: {df['video_frame'].max()}")
    except Exception as e:
        print(f"读取文件失败: {e}")
        import traceback
        traceback.print_exc()