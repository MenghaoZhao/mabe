import cv2
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

def generate_mouse_video(tracking_file, output_file, fps=30, frame_size=(640, 480)):
    # 读取跟踪数据
    df = pd.read_parquet(tracking_file)
    
    # 初始化视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_file, fourcc, fps, frame_size)
    
    # 获取所有视频帧
    video_frames = df['video_frame'].unique()
    
    # 定义身体部位的颜色
    body_part_colors = {
        'nose': (0, 0, 255),  # 红色
        'head': (0, 255, 0),  # 绿色
        'body_center': (255, 0, 0),  # 蓝色
        'tail_base': (0, 255, 255),  # 黄色
        'tail_midpoint': (255, 0, 255),  # 品红色
        'tail_tip': (255, 255, 0)  # 青色
    }
    
    # 定义鼠标颜色
    mouse_colors = {
        1: (0, 0, 255),  # 红色
        2: (0, 255, 0),  # 绿色
        3: (255, 0, 0),  # 蓝色
        4: (0, 255, 255)  # 黄色
    }
    
    # 遍历每个视频帧
    for frame_num in tqdm(video_frames[:1000]):
        # 创建一个黑色背景
        frame = np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)
        
        # 获取当前帧的所有数据
        frame_data = df[df['video_frame'] == frame_num]
        
        # 获取所有鼠标ID
        mouse_ids = frame_data['mouse_id'].unique()
        
        # 遍历每个鼠标
        for mouse_id in mouse_ids:
            mouse_data = frame_data[frame_data['mouse_id'] == mouse_id]
            
            # 获取鼠标的身体部位
            body_parts = mouse_data['bodypart'].unique()
            
            # 绘制鼠标的身体部位
            for body_part in body_parts:
                part_data = mouse_data[mouse_data['bodypart'] == body_part]
                x = int(part_data['x'].values[0])
                y = int(part_data['y'].values[0])
                
                # 确保坐标在帧范围内
                x = max(0, min(x, frame_size[0] - 1))
                y = max(0, min(y, frame_size[1] - 1))
                
                # 绘制身体部位
                color = body_part_colors.get(body_part, (255, 255, 255))
                cv2.circle(frame, (x, y), 5, color, -1)
                
                # 绘制身体部位名称
                cv2.putText(frame, body_part, (x + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # 绘制鼠标ID
            if 'body_center' in body_parts:
                center_data = mouse_data[mouse_data['bodypart'] == 'body_center']
                x = int(center_data['x'].values[0])
                y = int(center_data['y'].values[0])
                cv2.putText(frame, f'Mouse {mouse_id}', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mouse_colors.get(mouse_id, (255, 255, 255)), 2)
        
        # 绘制帧号
        cv2.putText(frame, f'Frame: {frame_num}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # 写入帧
        out.write(frame)
    
    # 释放视频写入器
    out.release()
    print(f'视频已生成: {output_file}')

if __name__ == '__main__':
    # 示例用法
    tracking_file = 'h:/kaggle/MABe-mouse-behavior-detection/train_tracking/BoisterousParrot/402963089.parquet'
    # tracking_file = 'h:/kaggle/MABe-mouse-behavior-detection/train_tracking/AdaptableSnail/1643942986.parquet'
    output_file = 'h:/kaggle/MABe-mouse-behavior-detection/mouse_behavior_video.mp4'
    generate_mouse_video(tracking_file, output_file)