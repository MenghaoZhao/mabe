import pandas as pd
import numpy as np
import cv2
import os
from tqdm import tqdm
import json

class MouseVideoGenerator:
    def __init__(self, root_path='./'):
        self.root_path = root_path
        self.train_tracking_path = os.path.join(root_path, 'train_tracking')
        self.train_annotation_path = os.path.join(root_path, 'train_annotation')
        
        # 身体部位颜色
        self.bodypart_colors = {
            'body_center': (0, 255, 0),      # 绿色
            'nose': (0, 0, 255),              # 红色
            'tail_base': (255, 0, 0),         # 蓝色
            'ear_left': (255, 255, 0),        # 青色
            'ear_right': (255, 0, 255),       # 品红
            'forepaw_left': (0, 255, 255),    # 黄色
            'forepaw_right': (128, 0, 128),   # 紫色
            'hindpaw_left': (128, 128, 0),    # 橄榄色
            'hindpaw_right': (0, 128, 128),   # 蓝绿色
            'tail_mid': (128, 128, 128),      # 灰色
            'tail_tip': (192, 192, 192)       # 银色
        }
        
        # 动作颜色
        self.action_colors = {
            'avoid': (0, 0, 255),
            'attack': (255, 0, 0),
            'chase': (0, 255, 255),
            'chaseattack': (255, 255, 0),
            'mount': (255, 0, 255),
            'sniff': (0, 128, 0),
            'approach': (0, 128, 128),
            'submit': (128, 0, 128),
            'intromit': (128, 128, 0),
            'disengage': (128, 128, 128),
            'dominancemount': (0, 255, 128)
        }
    
    def load_tracking_data(self, lab_id, video_id):
        """加载跟踪数据"""
        tracking_path = os.path.join(self.train_tracking_path, f'{lab_id}/{video_id}.parquet')
        df = pd.read_parquet(tracking_path)
        return df
    
    def load_annotation_data(self, lab_id, video_id):
        """加载注释数据"""
        annotation_path = os.path.join(self.train_annotation_path, f'{lab_id}/{video_id}.parquet')
        if os.path.exists(annotation_path):
            df = pd.read_parquet(annotation_path)
            return df
        return None
    
    def get_frame_data(self, tracking_df, frame_num):
        """获取指定帧的所有小鼠数据"""
        frame_data = tracking_df[tracking_df['video_frame'] == frame_num]
        return frame_data
    
    def get_annotations_for_frame(self, annotation_df, frame_num):
        """获取指定帧的所有注释"""
        if annotation_df is None:
            return []
        
        annotations = annotation_df[
            (annotation_df['start_frame'] <= frame_num) & 
            (annotation_df['stop_frame'] > frame_num)
        ]
        return annotations.to_dict('records')
    
    def draw_mouse(self, frame, mouse_data):
        """在帧上绘制一个小鼠的身体部位"""
        bodyparts = mouse_data.groupby('bodypart').first()
        
        # 绘制身体部位
        for bodypart, row in bodyparts.iterrows():
            x, y = int(row['x']), int(row['y'])
            color = self.bodypart_colors.get(bodypart, (255, 255, 255))
            cv2.circle(frame, (x, y), 5, color, -1)
            cv2.putText(frame, bodypart[:3], (x+10, y+10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
        
        # 连接身体部位（如果有足够的点）
        if len(bodyparts) >= 2:
            points = []
            for part in ['nose', 'body_center', 'tail_base']:
                if part in bodyparts.index:
                    x, y = int(bodyparts.loc[part]['x']), int(bodyparts.loc[part]['y'])
                    points.append((x, y))
            
            if len(points) >= 2:
                cv2.polylines(frame, [np.array(points)], False, (0, 255, 0), 2)
    
    def draw_annotations(self, frame, annotations, frame_num):
        """在帧上绘制注释"""
        if not annotations:
            return
        
        y_offset = 30
        for i, annot in enumerate(annotations[:5]):  # 最多显示5个
            action = annot['action']
            agent_id = annot['agent_id']
            target_id = annot['target_id']
            color = self.action_colors.get(action, (255, 255, 255))
            
            text = f"Frame {frame_num}: Mouse {agent_id} -> {target_id}: {action}"
            cv2.putText(frame, text, (10, y_offset + i*25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def generate_video(self, lab_id, video_id, output_path, start_frame=0, end_frame=None, fps=10):
        """
        生成可视化视频
        
        Args:
            lab_id: 实验室ID
            video_id: 视频ID
            output_path: 输出视频路径
            start_frame: 起始帧
            end_frame: 结束帧（None表示到最后）
            fps: 视频帧率
        """
        print(f"Loading data for {lab_id}/{video_id}...")
        
        # 加载数据
        tracking_df = self.load_tracking_data(lab_id, video_id)
        annotation_df = self.load_annotation_data(lab_id, video_id)
        
        # 获取视频范围
        all_frames = sorted(tracking_df['video_frame'].unique())
        if end_frame is None:
            end_frame = all_frames[-1]
        
        # 过滤帧范围
        frames_to_process = [f for f in all_frames if start_frame <= f <= end_frame]
        
        if not frames_to_process:
            print("No frames to process!")
            return
        
        # 获取图像尺寸
        first_frame = self.get_frame_data(tracking_df, frames_to_process[0])
        max_x = int(tracking_df['x'].max()) + 200
        max_y = int(tracking_df['y'].max()) + 200
        
        # 创建视频编写器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (max_x, max_y))
        
        print(f"Generating video from frame {start_frame} to {end_frame}...")
        
        # 处理每一帧
        for frame_num in tqdm(frames_to_process):
            # 创建空白帧
            frame = np.zeros((max_y, max_x, 3), dtype=np.uint8)
            
            # 获取当前帧数据
            frame_data = self.get_frame_data(tracking_df, frame_num)
            
            # 获取注释
            annotations = self.get_annotations_for_frame(annotation_df, frame_num)
            
            # 绘制所有小鼠
            mouse_ids = frame_data['mouse_id'].unique()
            for mouse_id in mouse_ids:
                mouse_data = frame_data[frame_data['mouse_id'] == mouse_id]
                self.draw_mouse(frame, mouse_data)
            
            # 绘制注释
            self.draw_annotations(frame, annotations, frame_num)
            
            # 添加小鼠ID标签
            for mouse_id in mouse_ids:
                mouse_data = frame_data[frame_data['mouse_id'] == mouse_id]
                if 'body_center' in mouse_data['bodypart'].values:
                    center = mouse_data[mouse_data['bodypart'] == 'body_center'].iloc[0]
                    x, y = int(center['x']), int(center['y'])
                    cv2.putText(frame, f"Mouse {mouse_id}", (x-30, y-30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # 写入视频
            out.write(frame)
        
        out.release()
        print(f"Video saved to {output_path}")


if __name__ == '__main__':
    # 示例使用
    generator = MouseVideoGenerator(root_path='./')
    
    # 生成一个视频片段
    lab_id = 'AdaptableSnail'
    video_id = 878123481
    output_path = f'output/{lab_id}_{video_id}_preview.mp4'
    
    os.makedirs('output', exist_ok=True)
    
    # 生成前100帧
    generator.generate_video(
        lab_id=lab_id,
        video_id=video_id,
        output_path=output_path,
        start_frame=0,
        end_frame=1000,
        fps=10
    )