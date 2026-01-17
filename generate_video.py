"""
根据小鼠观测数据生成视频的工具
视频每一帧显示小鼠的身体位置以及动作
"""

import pandas as pd
import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.patches as patches
import argparse
import json

class MouseVideoGenerator:
    def __init__(self, tracking_data_path, annotation_data_path=None):
        """
        初始化视频生成器
        
        Args:
            tracking_data_path: 追踪数据的parquet文件路径
            annotation_data_path: 注释数据的parquet文件路径（可选）
        """
        self.tracking_data_path = tracking_data_path
        self.annotation_data_path = annotation_data_path
        self.tracking_data = None
        self.annotation_data = None
        self.video_frames = None
        self.num_frames = 0
        
    def load_data(self):
        """加载追踪数据和注释数据"""
        print(f"加载追踪数据: {self.tracking_data_path}")
        self.tracking_data = pd.read_parquet(self.tracking_data_path)
        
        # 获取视频帧数
        self.video_frames = sorted(self.tracking_data['video_frame'].unique())
        self.num_frames = len(self.video_frames)
        print(f"视频帧数: {self.num_frames}")
        
        # 加载注释数据
        if self.annotation_data_path and Path(self.annotation_data_path).exists():
            print(f"加载注释数据: {self.annotation_data_path}")
            self.annotation_data = pd.read_parquet(self.annotation_data_path)
            print(f"动作注释数量: {len(self.annotation_data)}")
        else:
            print("未找到注释数据文件，将只显示身体位置")
    
    def get_frame_data(self, frame_num):
        """获取指定帧的数据"""
        frame_data = self.tracking_data[self.tracking_data['video_frame'] == frame_num]
        
        mouse_data = {}
        for mouse_id in frame_data['mouse_id'].unique():
            mouse_frame = frame_data[frame_data['mouse_id'] == mouse_id]
            bodyparts = {}
            for _, row in mouse_frame.iterrows():
                bodyparts[row['bodypart']] = (row['x'], row['y'])
            mouse_data[mouse_id] = bodyparts
        
        return mouse_data
    
    def get_frame_actions(self, frame_num):
        """获取指定帧的动作"""
        if self.annotation_data is None:
            return []
        
        actions = []
        for _, row in self.annotation_data.iterrows():
            start_frame = int(row['start_frame'])
            stop_frame = int(row['stop_frame'])
            if start_frame <= frame_num < stop_frame:
                actions.append({
                    'agent_id': row['agent_id'],
                    'target_id': row['target_id'],
                    'action': row['action'],
                    'start_frame': start_frame,
                    'stop_frame': stop_frame
                })
        
        return actions
    
    def create_frame_image(self, frame_num, width=800, height=600, show_actions=True):
        """
        创建指定帧的图像
        
        Args:
            frame_num: 帧编号
            width: 图像宽度
            height: 图像高度
            show_actions: 是否显示动作
            
        Returns:
            图像数组
        """
        fig, ax = plt.subplots(figsize=(width/100, height/100), dpi=100)
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title(f'Frame {frame_num}')
        ax.grid(True, alpha=0.3)
        
        mouse_data = self.get_frame_data(frame_num)
        
        bodypart_colors = {
            'body_center': '#FF0000',
            'nose': '#00FF00',
            'ear_left': '#0000FF',
            'ear_right': '#FF00FF',
            'tail_base': '#FFFF00',
            'tail_mid': '#00FFFF'
        }
        
        bodypart_names = {
            'body_center': '身体中心',
            'nose': '鼻子',
            'ear_left': '左耳',
            'ear_right': '右耳',
            'tail_base': '尾巴根部',
            'tail_mid': '尾巴中部'
        }
        
        mouse_colors = {
            0: '#FF6B6B',
            1: '#4ECDC4',
            2: '#45B7D1',
            3: '#96CEB4',
            4: '#FFEAA7',
            5: '#DDA0DD'
        }
        
        for mouse_id, bodyparts in mouse_data.items():
            color = mouse_colors.get(mouse_id % len(mouse_colors), '#000000')
            
            if 'body_center' in bodyparts:
                x, y = bodyparts['body_center']
                ax.plot(x, y, 'o', color=color, markersize=15, alpha=0.7, 
                        label=f'Mouse {mouse_id}')
            
            for bodypart, (x, y) in bodyparts.items():
                if bodypart != 'body_center':
                    bp_color = bodypart_colors.get(bodypart, '#888888')
                    ax.plot(x, y, 'o', color=bp_color, markersize=8)
                    ax.text(x + 5, y, bodypart_names.get(bodypart, bodypart), 
                            fontsize=6, color='black', bbox=dict(facecolor='white', alpha=0.7))
            
            if len(bodyparts) >= 2:
                points = []
                for bp in ['nose', 'ear_left', 'ear_right', 'tail_base', 'tail_mid']:
                    if bp in bodyparts:
                        points.append(bodyparts[bp])
                if len(points) >= 2:
                    poly = patches.Polygon(points, closed=True, color=color, alpha=0.2)
                    ax.add_patch(poly)
        
        if show_actions and self.annotation_data is not None:
            actions = self.get_frame_actions(frame_num)
            if actions:
                action_text = "\n当前动作:"
                for action in actions[:5]:
                    action_text += f"\nMouse {action['agent_id']} -> Mouse {action['target_id']}: {action['action']}"
                ax.text(10, height - 20, action_text, fontsize=8, 
                        color='red', bbox=dict(facecolor='white', alpha=0.8))
        
        ax.legend(loc='upper right', fontsize=6)
        
        canvas = FigureCanvas(fig)
        canvas.draw()
        
        buf = canvas.buffer_rgba()
        image = np.asarray(buf)
        
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        
        plt.close(fig)
        
        return image
    
    def generate_video(self, output_path, start_frame=0, end_frame=None, 
                      fps=30, width=800, height=600, show_actions=True):
        """
        生成视频
        
        Args:
            output_path: 输出视频路径
            start_frame: 起始帧
            end_frame: 结束帧
            fps: 帧率
            width: 视频宽度
            height: 视频高度
            show_actions: 是否显示动作
        """
        if end_frame is None:
            end_frame = self.num_frames
        
        end_frame = min(end_frame, self.num_frames)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"开始生成视频: {output_path}")
        print(f"帧范围: {start_frame} - {end_frame}")
        print(f"总帧数: {end_frame - start_frame}")
        
        for frame_num in range(start_frame, end_frame):
            if frame_num % 100 == 0:
                print(f"处理帧: {frame_num}/{end_frame}")
            
            image = self.create_frame_image(frame_num, width, height, show_actions)
            
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            out.write(image_bgr)
        
        out.release()
        print(f"视频生成完成: {output_path}")

def main():
    parser = argparse.ArgumentParser(description='根据小鼠观测数据生成视频')
    parser.add_argument('--tracking', type=str, required=True, 
                      help='追踪数据的parquet文件路径')
    parser.add_argument('--annotation', type=str, default=None, 
                      help='注释数据的parquet文件路径（可选）')
    parser.add_argument('--output', type=str, default='mouse_behavior.mp4', 
                      help='输出视频文件路径')
    parser.add_argument('--start', type=int, default=0, 
                      help='起始帧')
    parser.add_argument('--end', type=int, default=None, 
                      help='结束帧')
    parser.add_argument('--fps', type=int, default=30, 
                      help='帧率')
    parser.add_argument('--width', type=int, default=800, 
                      help='视频宽度')
    parser.add_argument('--height', type=int, default=600, 
                      help='视频高度')
    parser.add_argument('--no-actions', action='store_true', 
                      help='不显示动作')
    
    args = parser.parse_args()
    
    generator = MouseVideoGenerator(args.tracking, args.annotation)
    generator.load_data()
    
    generator.generate_video(
        args.output,
        start_frame=args.start,
        end_frame=args.end,
        fps=args.fps,
        width=args.width,
        height=args.height,
        show_actions=not args.no_actions
    )

if __name__ == '__main__':
    main()
