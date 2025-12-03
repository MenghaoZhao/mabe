import pandas as pd
import numpy as np
import cv2
import os
from tqdm import tqdm

class MouseVideoGenerator:
    def __init__(self, lab_id, video_id, output_path="output_video.mp4"):
        self.lab_id = lab_id
        self.video_id = video_id
        self.output_path = output_path
        self.tracking_data = None
        self.annotation_data = None
        self.unique_mice = None
        self.body_parts = None
        self.frame_rate = 30  # 假设帧率为30fps
        self.video_width = 1280  # 视频宽度
        self.video_height = 720   # 视频高度
        
        # 颜色映射，为不同的老鼠分配不同的颜色
        self.mouse_colors = {
            1: (255, 0, 0),      # 蓝色
            2: (0, 255, 0),      # 绿色
            3: (0, 0, 255),      # 红色
            4: (255, 255, 0),    # 黄色
            5: (255, 0, 255),    # 紫色
            6: (0, 255, 255),    # 青色
            7: (128, 0, 0),      # 深蓝色
            8: (0, 128, 0),      # 深绿色
            9: (0, 0, 128)       # 深红色
        }
        
        # 动作标签颜色
        self.action_color = (255, 255, 255)
        
        # 加载数据
        self._load_data()
        
    def _load_data(self):
        """加载跟踪数据和标注数据"""
        # 加载跟踪数据
        tracking_path = f"train_tracking/{self.lab_id}/{self.video_id}.parquet"
        if not os.path.exists(tracking_path):
            raise FileNotFoundError(f"跟踪数据文件不存在: {tracking_path}")
        self.tracking_data = pd.read_parquet(tracking_path)
        
        # 加载标注数据
        annotation_path = f"train_annotation/{self.lab_id}/{self.video_id}.parquet"
        if os.path.exists(annotation_path):
            self.annotation_data = pd.read_parquet(annotation_path)
        else:
            print(f"警告: 标注数据文件不存在: {annotation_path}")
            self.annotation_data = None
        
        # 获取唯一的老鼠ID和身体部位
        self.unique_mice = sorted(self.tracking_data['mouse_id'].unique())
        self.body_parts = sorted(self.tracking_data['bodypart'].unique())
        
        # 计算x和y的范围，用于归一化
        self.x_min = self.tracking_data['x'].min()
        self.x_max = self.tracking_data['x'].max()
        self.y_min = self.tracking_data['y'].min()
        self.y_max = self.tracking_data['y'].max()
        
        print(f"数据加载完成:")
        print(f"  - 老鼠数量: {len(self.unique_mice)}")
        print(f"  - 身体部位数量: {len(self.body_parts)}")
        print(f"  - 总帧数: {self.tracking_data['video_frame'].nunique()}")
        print(f"  - X范围: {self.x_min:.2f} - {self.x_max:.2f}")
        print(f"  - Y范围: {self.y_min:.2f} - {self.y_max:.2f}")
        
    def _normalize_coordinates(self, x, y):
        """将原始坐标归一化到视频尺寸范围内"""
        if self.x_max == self.x_min:
            norm_x = self.video_width / 2
        else:
            norm_x = ((x - self.x_min) / (self.x_max - self.x_min)) * self.video_width
        
        if self.y_max == self.y_min:
            norm_y = self.video_height / 2
        else:
            norm_y = ((y - self.y_min) / (self.y_max - self.y_min)) * self.video_height
        
        # 确保坐标在有效范围内
        norm_x = np.clip(norm_x, 0, self.video_width - 1)
        norm_y = np.clip(norm_y, 0, self.video_height - 1)
        
        return int(norm_x), int(norm_y)
    
    def _get_mouse_data_for_frame(self, frame_number):
        """获取指定帧中所有老鼠的数据"""
        frame_data = self.tracking_data[self.tracking_data['video_frame'] == frame_number]
        
        # 按老鼠ID分组
        mouse_data = {}
        for mouse_id in self.unique_mice:
            mouse_parts = frame_data[frame_data['mouse_id'] == mouse_id]
            if not mouse_parts.empty:
                # 创建身体部位坐标字典
                parts_dict = {}
                for _, row in mouse_parts.iterrows():
                    if not pd.isna(row['x']) and not pd.isna(row['y']):
                        norm_x, norm_y = self._normalize_coordinates(row['x'], row['y'])
                        parts_dict[row['bodypart']] = (norm_x, norm_y)
                
                if parts_dict:
                    mouse_data[mouse_id] = parts_dict
        
        return mouse_data
    
    def _get_actions_for_frame(self, frame_number):
        """获取指定帧中的动作"""
        if self.annotation_data is None:
            return []
        
        # 查找包含当前帧的动作
        actions = self.annotation_data[
            (self.annotation_data['start_frame'] <= frame_number) & 
            (self.annotation_data['stop_frame'] >= frame_number)
        ]
        
        return actions.to_dict('records')
    
    def _draw_mouse(self, img, mouse_id, parts_dict):
        """在图像上绘制一只老鼠的身体部位和连接线"""
        color = self.mouse_colors.get(mouse_id, (128, 128, 128))  # 默认灰色
        
        # 绘制身体部位点
        for part_name, (x, y) in parts_dict.items():
            # 绘制点
            cv2.circle(img, (x, y), 3, color, -1)
            
            # 在点旁边绘制身体部位名称
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(img, part_name[:4], (x + 5, y - 5), font, 0.3, color, 1, cv2.LINE_AA)
        
        # 绘制连接线（定义身体部位之间的连接关系）
        connections = [
            ('nose', 'headpiece_topfrontright'),
            ('nose', 'headpiece_topfrontleft'),
            ('headpiece_topfrontright', 'headpiece_topbackright'),
            ('headpiece_topfrontleft', 'headpiece_topbackleft'),
            ('headpiece_topbackright', 'headpiece_bottombackright'),
            ('headpiece_topbackleft', 'headpiece_bottombackleft'),
            ('headpiece_bottombackright', 'body_center'),
            ('headpiece_bottombackleft', 'body_center'),
            ('body_center', 'tail_base'),
            ('tail_base', 'tail_midpoint'),
            ('tail_midpoint', 'tail_tip'),
            ('ear_left', 'headpiece_topbackleft'),
            ('ear_right', 'headpiece_topbackright'),
            ('lateral_left', 'body_center'),
            ('lateral_right', 'body_center')
        ]
        
        for part1, part2 in connections:
            if part1 in parts_dict and part2 in parts_dict:
                x1, y1 = parts_dict[part1]
                x2, y2 = parts_dict[part2]
                cv2.line(img, (x1, y1), (x2, y2), color, 1)
        
        # 在身体中心位置绘制老鼠ID
        if 'body_center' in parts_dict:
            x, y = parts_dict['body_center']
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(img, f"Mouse {mouse_id}", (x - 30, y - 20), font, 0.4, color, 1, cv2.LINE_AA)
    
    def _draw_actions(self, img, actions):
        """在图像上绘制动作标签"""
        if not actions:
            return
        
        # 在图像顶部绘制动作信息
        font = cv2.FONT_HERSHEY_SIMPLEX
        y_offset = 30
        
        for i, action in enumerate(actions[:5]):  # 最多显示5个动作
            action_text = f"Agent {action['agent_id']} -> Target {action['target_id']}: {action['action']}"
            cv2.putText(img, action_text, (10, y_offset + i * 20), font, 0.5, self.action_color, 1, cv2.LINE_AA)
    
    def generate_video(self, start_frame=None, end_frame=None, max_frames=None):
        """生成视频"""
        # 获取所有唯一的帧
        all_frames = sorted(self.tracking_data['video_frame'].unique())
        
        # 确定要处理的帧范围
        if start_frame is None:
            start_frame = all_frames[0]
        if end_frame is None:
            end_frame = all_frames[-1]
        
        # 过滤帧范围
        frames_to_process = [f for f in all_frames if start_frame <= f <= end_frame]
        
        # 如果指定了最大帧数，进一步限制
        if max_frames is not None and len(frames_to_process) > max_frames:
            step = len(frames_to_process) // max_frames
            frames_to_process = frames_to_process[::step][:max_frames]
        
        print(f"开始生成视频:")
        print(f"  - 帧范围: {start_frame} 到 {end_frame}")
        print(f"  - 处理帧数: {len(frames_to_process)}")
        
        # 创建视频写入对象
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.output_path, fourcc, self.frame_rate, (self.video_width, self.video_height))
        
        # 处理每一帧
        for frame_number in tqdm(frames_to_process, desc="生成视频帧"):
            # 创建黑色背景
            img = np.zeros((self.video_height, self.video_width, 3), dtype=np.uint8)
            
            # 获取当前帧的老鼠数据
            mouse_data = self._get_mouse_data_for_frame(frame_number)
            
            # 绘制每只老鼠
            for mouse_id, parts_dict in mouse_data.items():
                self._draw_mouse(img, mouse_id, parts_dict)
            
            # 获取并绘制当前帧的动作
            actions = self._get_actions_for_frame(frame_number)
            self._draw_actions(img, actions)
            
            # 绘制帧号
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(img, f"Frame: {frame_number}", (10, self.video_height - 10), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            
            # 写入帧
            out.write(img)
        
        # 释放资源
        out.release()
        
        print(f"视频生成完成!")
        print(f"输出文件: {self.output_path}")
        print(f"视频尺寸: {self.video_width}x{self.video_height}")
        print(f"帧率: {self.frame_rate}fps")
        print(f"总时长: {len(frames_to_process)/self.frame_rate:.2f}秒")


# 使用示例
if __name__ == "__main__":
    # 示例参数
    lab_id = "AdaptableSnail"
    video_id = 1643942986
    output_path = "mouse_behavior_video.mp4"
    
    # 创建视频生成器
    generator = MouseVideoGenerator(lab_id, video_id, output_path)
    
    # 生成视频（可以指定帧范围和最大帧数）
    # 例如：只生成前1000帧
    generator.generate_video(max_frames=1000)
    
    print("\n使用说明:")
    print("1. 修改 lab_id 和 video_id 以使用不同的数据集")
    print("2. 使用 start_frame 和 end_frame 参数指定帧范围")
    print("3. 使用 max_frames 参数限制生成的帧数")
    print("4. 生成的视频将显示老鼠的身体部位、连接线和当前动作")