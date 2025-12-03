import pandas as pd
import numpy as np
import cv2
import os
from pathlib import Path

class MouseVideoGenerator:
    def __init__(self, tracking_data_path, annotation_data_path=None, 
                 frame_width=800, frame_height=600, fps=10):
        self.tracking_data_path = tracking_data_path
        self.annotation_data_path = annotation_data_path
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.fps = fps
        
        # 读取注释数据（如果提供）
        self.annotation_data = None
        if annotation_data_path:
            self.annotation_data = pd.read_csv(annotation_data_path)
        
        # 颜色映射 - 用于区分不同小鼠
        self.mouse_colors = {
            'mouse1': (0, 255, 0),   # 绿色
            'mouse2': (255, 0, 0),   # 蓝色
            'mouse3': (0, 0, 255),   # 红色
            'mouse4': (255, 255, 0)  # 黄色
        }
    
    def read_tracking_data(self, tracking_file_name):
        """读取单个跟踪数据文件"""
        file_path = os.path.join(self.tracking_data_path, tracking_file_name)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Tracking file not found: {file_path}")
        
        # 读取parquet文件
        df = pd.read_parquet(file_path)
        print(df.head())
        return df
    
    def get_behavior_label(self, mouse_id, frame_number):
        """根据小鼠ID和帧号获取行为标签"""
        if self.annotation_data is None:
            return "Unknown"
        
        # 过滤数据
        filtered = self.annotation_data[
            (self.annotation_data['mouse_id'] == mouse_id) & 
            (self.annotation_data['frame'] == frame_number)
        ]
        
        if filtered.empty:
            return "Unknown"
        
        # 返回第一个标签（假设每个帧只有一个标签）
        return filtered.iloc[0]['behavior']
    
    def draw_frame(self, frame_data, frame_number):
        """绘制单个帧"""
        # 创建一个空白图像
        frame = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
        
        # 绘制所有小鼠
        for mouse_idx, (mouse_id, mouse_data) in enumerate(frame_data.groupby('mouse_id')):
            # 获取小鼠颜色
            color_key = f"mouse{mouse_idx + 1}"
            color = self.mouse_colors.get(color_key, (255, 255, 255))
            
            # 获取小鼠位置
            x = mouse_data['x'].values[0]
            y = mouse_data['y'].values[0]
            
            # 将位置转换为图像坐标
            img_x = int((x / 1000) * self.frame_width)  # 假设x范围是0-1000
            img_y = int((y / 1000) * self.frame_height)  # 假设y范围是0-1000
            
            # 绘制小鼠（圆圈）
            cv2.circle(frame, (img_x, img_y), 10, color, -1)
            
            # 绘制小鼠ID
            cv2.putText(frame, f"Mouse {mouse_id}", (img_x - 20, img_y - 15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # 获取并绘制行为标签
            # behavior = self.get_behavior_label(mouse_id, frame_number)
            # cv2.putText(frame, f"{behavior}", (img_x - 20, img_y + 25), 
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # 绘制帧号
        cv2.putText(frame, f"Frame: {frame_number}", (10, 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        return frame
    
    def generate_video(self, tracking_file_name, output_video_path, start_frame=0, end_frame=None):
        """生成视频"""
        # 读取跟踪数据
        tracking_data = self.read_tracking_data(tracking_file_name)
        
        # 确定帧范围
        if end_frame is None:
            end_frame = tracking_data['video_frame'].max()
        
        # 创建视频编写器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, self.fps, 
                               (self.frame_width, self.frame_height))
        
        # 处理每个帧
        for frame_number in range(start_frame, end_frame + 1):
            # 获取当前帧的数据
            frame_data = tracking_data[tracking_data['video_frame'] == frame_number]
            
            if frame_data.empty:
                # 如果当前帧没有数据，创建一个空白帧
                frame = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
                cv2.putText(frame, f"Frame: {frame_number} (No Data)", (10, 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            else:
                # 绘制当前帧
                frame = self.draw_frame(frame_data, frame_number)
            
            # 写入视频
            out.write(frame)
            
            # 显示进度
            if (frame_number - start_frame) % 100 == 0:
                print(f"Processed frame {frame_number} of {end_frame}")
        
        # 释放资源
        out.release()
        # cv2.destroyAllWindows()
        
        print(f"Video generated successfully: {output_video_path}")

# 使用示例
if __name__ == "__main__":
    # 初始化视频生成器
    generator = MouseVideoGenerator(
        tracking_data_path="h:\kaggle\MABe-mouse-behavior-detection\train_tracking\CRIM13",
        annotation_data_path="h:\kaggle\MABe-mouse-behavior-detection\train.csv",
        frame_width=800,
        frame_height=600,
        fps=10
    )
    
    # 生成视频
    tracking_file = "1009459450.parquet"  # 选择一个跟踪数据文件
    output_video = "mouse_behavior_video.mp4"
    
    generator.generate_video(
        tracking_file_name=tracking_file,
        output_video_path=output_video,
        start_frame=0,
        end_frame=1000  # 生成前1000帧
    )