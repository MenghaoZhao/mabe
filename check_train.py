import pandas as pd
import os

# 读取train.csv文件
train_file = r'h:\kaggle\MABe-mouse-behavior-detection\train.csv'

# 检查文件是否存在
if not os.path.exists(train_file):
    print(f"文件不存在: {train_file}")
else:
    try:
        df = pd.read_csv(train_file)
        print("train.csv前5行:")
        print(df.head())
        print("\ntrain.csv列名:")
        print(df.columns.tolist())
        print("\nBoisterousParrot视频信息:")
        boisterous_parrot = df[df['lab_id'] == 'BoisterousParrot']
        print(boisterous_parrot[['video_id', 'frames_per_second', 'video_duration_sec', 'body_parts_tracked']])
    except Exception as e:
        print(f"读取文件失败: {e}")
        import traceback
        traceback.print_exc()