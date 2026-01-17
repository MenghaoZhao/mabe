import pandas as pd
import numpy as np
import cv2
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import json


class MouseVideoGenerator:
    def __init__(
        self,
        tracking_data_path: str,
        annotation_data_path: Optional[str] = None,
        frame_width: int = 800,
        frame_height: int = 600,
        fps: int = 10
    ):
        self.tracking_data_path = Path(tracking_data_path)
        self.annotation_data_path = Path(annotation_data_path) if annotation_data_path else None
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.fps = fps
        
        self.tracking_data = None
        self.annotation_data = None
        self.mouse_colors = {}
        self.action_colors = {}
        
    def load_tracking_data(self, lab_id: str, video_id: int) -> pd.DataFrame:
        tracking_file = self.tracking_data_path / lab_id / f"{video_id}.parquet"
        if not tracking_file.exists():
            raise FileNotFoundError(f"Tracking data not found: {tracking_file}")
        
        self.tracking_data = pd.read_parquet(tracking_file)
        
        pivot_data = self.tracking_data.pivot(
            columns=['mouse_id', 'bodypart'],
            index='video_frame',
            values=['x', 'y']
        )
        pivot_data = pivot_data.reorder_levels([1, 2, 0], axis=1).T.sort_index().T
        
        return pivot_data
    
    def load_annotation_data(self, lab_id: str, video_id: int) -> pd.DataFrame:
        if self.annotation_data_path is None:
            return None
        
        annotation_file = self.annotation_data_path / lab_id / f"{video_id}.parquet"
        if not annotation_file.exists():
            print(f"Warning: Annotation data not found: {annotation_file}")
            return None
        
        self.annotation_data = pd.read_parquet(annotation_file)
        return self.annotation_data
    
    def get_action_for_frame(self, frame_num: int) -> List[Dict]:
        if self.annotation_data is None:
            return []
        
        actions = []
        for _, row in self.annotation_data.iterrows():
            if row['start_frame'] <= frame_num <= row['stop_frame']:
                actions.append({
                    'agent_id': row['agent_id'],
                    'target_id': row['target_id'],
                    'action': row['action']
                })
        return actions
    
    def get_mouse_color(self, mouse_id: int) -> Tuple[int, int, int]:
        if mouse_id not in self.mouse_colors:
            colors = [
                (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
                (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
                (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128)
            ]
            self.mouse_colors[mouse_id] = colors[mouse_id % len(colors)]
        return self.mouse_colors[mouse_id]
    
    def get_action_color(self, action: str) -> Tuple[int, int, int]:
        if action not in self.action_colors:
            action_hash = hash(action) % 16777216
            self.action_colors[action] = (
                (action_hash >> 16) & 255,
                (action_hash >> 8) & 255,
                action_hash & 255
            )
        return self.action_colors[action]
    
    def draw_mouse_skeleton(self, frame: np.ndarray, frame_data: pd.Series, mouse_id: int):
        color = self.get_mouse_color(mouse_id)
        
        bodyparts = []
        for col in frame_data.index:
            if col[0] == mouse_id:
                bodypart_name = col[1]
                x = frame_data[(mouse_id, bodypart_name, 'x')]
                y = frame_data[(mouse_id, bodypart_name, 'y')]
                
                if pd.notna(x) and pd.notna(y):
                    bodyparts.append((bodypart_name, int(x), int(y)))
        
        bodypart_dict = {bp[0]: (bp[1], bp[2]) for bp in bodyparts}
        
        connections = [
            ('nose', 'neck'),
            ('neck', 'body_center'),
            ('body_center', 'tail_base'),
            ('tail_base', 'tail_midpoint'),
            ('tail_midpoint', 'tail_tip'),
            ('neck', 'ear_left'),
            ('neck', 'ear_right'),
            ('body_center', 'lateral_left'),
            ('body_center', 'lateral_right')
        ]
        
        for bp1, bp2 in connections:
            if bp1 in bodypart_dict and bp2 in bodypart_dict:
                pt1 = bodypart_dict[bp1]
                pt2 = bodypart_dict[bp2]
                # cv2.line(frame, pt1, pt2, color, 2)
        
        for bp_name, x, y in bodyparts:
            # if bp_name in ['tail_tip','nose','body_center', 'tail_base','neck','ear_left','ear_right']:
            #     continue
            radius = 4 if bp_name in ['nose', 'tail_tip'] else 3
            cv2.circle(frame, (x, y), radius, color, -1)
        
        # if 'body_center' in bodypart_dict:
        #     x, y = bodypart_dict['body_center']
        #     cv2.putText(frame, f"Mouse {mouse_id}", (x + 10, y - 10),
        #                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    def draw_actions(self, frame: np.ndarray, actions: List[Dict], frame_num: int):
        y_offset = 30
        for action in actions:
            agent_id = action['agent_id']
            target_id = action['target_id']
            action_name = action['action']
            print('has action', frame_num, action_name)
            
            agent_color = self.get_mouse_color(agent_id)
            target_color = self.get_mouse_color(target_id)
            
            text = f"Mouse {agent_id} -> Mouse {target_id}: {action_name}"
            
            cv2.rectangle(frame, (10, y_offset - 20), (frame.shape[1] - 10, y_offset + 5),
                         (0, 0, 0), -1)
            
            cv2.putText(frame, text, (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            y_offset += 35
        
        cv2.putText(frame, f"Frame: {frame_num}", (10, frame.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def generate_frame(self, frame_num: int, pivot_data: pd.DataFrame) -> np.ndarray:
        frame = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
        
        if frame_num not in pivot_data.index:
            return frame
        
        frame_data = pivot_data.loc[frame_num]
        
        mouse_ids = set(col[0] for col in frame_data.index if col[0] != 'video_frame')
        # print("mouse ids", mouse_ids)
        for mouse_id in sorted(mouse_ids):
            try:
                self.draw_mouse_skeleton(frame, frame_data, mouse_id)
            except Exception as e:
                print(f"Error drawing mouse {mouse_id} at frame {frame_num}: {e}")
        
        actions = self.get_action_for_frame(frame_num)
        self.draw_actions(frame, actions, frame_num)
        
        return frame
    
    def generate_video(
        self,
        lab_id: str,
        video_id: int,
        output_video_path: str,
        start_frame: int = 0,
        end_frame: Optional[int] = None
    ):
        print(f"Loading tracking data for {lab_id}/{video_id}...")
        pivot_data = self.load_tracking_data(lab_id, video_id)
        
        print(f"Loading annotation data for {lab_id}/{video_id}...")
        self.load_annotation_data(lab_id, video_id)
        
        if end_frame is None:
            end_frame = pivot_data.index.max()
        
        total_frames = end_frame - start_frame + 1
        print(f"Generating video from frame {start_frame} to {end_frame} ({total_frames} frames)...")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(
            output_video_path,
            fourcc,
            self.fps,
            (self.frame_width, self.frame_height)
        )
        
        for i in range(start_frame, end_frame + 1):
            if i % 100 == 0:
                print(f"Processed frame {i} of {end_frame}")
            
            frame = self.generate_frame(i, pivot_data)
            video_writer.write(frame)
        
        video_writer.release()
        print(f"Video generated successfully: {output_video_path}")
    
    def generate_video_from_tracking_file(
        self,
        tracking_file_name: str,
        output_video_path: str,
        start_frame: int = 0,
        end_frame: Optional[int] = None
    ):
        tracking_file = self.tracking_data_path / tracking_file_name
        if not tracking_file.exists():
            raise FileNotFoundError(f"Tracking file not found: {tracking_file}")
        
        print(f"Loading tracking data from {tracking_file_name}...")
        self.tracking_data = pd.read_parquet(tracking_file)
        
        pivot_data = self.tracking_data.pivot(
            columns=['mouse_id', 'bodypart'],
            index='video_frame',
            values=['x', 'y']
        )
        pivot_data = pivot_data.reorder_levels([1, 2, 0], axis=1).T.sort_index().T
        
        if end_frame is None:
            end_frame = pivot_data.index.max()
        
        total_frames = end_frame - start_frame + 1
        print(f"Generating video from frame {start_frame} to {end_frame} ({total_frames} frames)...")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(
            output_video_path,
            fourcc,
            self.fps,
            (self.frame_width, self.frame_height)
        )
        
        for i in range(start_frame, end_frame + 1):
            if i % 100 == 0:
                print(f"Processed frame {i} of {end_frame}")
            
            frame = self.generate_frame(i, pivot_data)
            video_writer.write(frame)
        
        video_writer.release()
        print(f"Video generated successfully: {output_video_path}")
