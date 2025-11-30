import pandas as pd
import cv2
import numpy as np
import os
from tqdm import tqdm

class MouseBehaviorVideoGenerator:
    def __init__(self, tracking_data_path, annotation_data_path=None):
        """
        Initialize the video generator.
        
        Args:
            tracking_data_path (str): Path to the tracking data parquet file
            annotation_data_path (str, optional): Path to the annotation data parquet file
        """
        self.tracking_data_path = tracking_data_path
        self.annotation_data_path = annotation_data_path
        
        # Load tracking data
        self.tracking_df = pd.read_parquet(tracking_data_path)
        
        # Load annotation data if provided
        self.annotation_df = None
        if annotation_data_path:
            self.annotation_df = pd.read_parquet(annotation_data_path)
        
        # Get unique video frames
        self.unique_frames = sorted(self.tracking_df['video_frame'].unique())
        
        # Get unique mouse IDs
        self.unique_mice = sorted(self.tracking_df['mouse_id'].unique())
        
        # Body parts to visualize
        self.body_parts = ['body_center', 'ear_left', 'ear_right', 'nose', 'tail_base']
        
        # Define colors for each mouse
        self.mouse_colors = {
            1: (0, 255, 0),    # Green
            2: (255, 0, 0),    # Red
            3: (0, 0, 255),    # Blue
            4: (255, 255, 0),  # Yellow
            5: (255, 0, 255),  # Magenta
            6: (0, 255, 255),  # Cyan
        }
    
    def get_actions_for_frame(self, frame_number):
        """
        Get all actions occurring in a specific frame.
        
        Args:
            frame_number (int): The frame number to check
            
        Returns:
            list: List of actions in the format (agent_id, target_id, action)
        """
        if self.annotation_df is None:
            return []
        
        actions = []
        for _, row in self.annotation_df.iterrows():
            if row['start_frame'] <= frame_number <= row['stop_frame']:
                actions.append((row['agent_id'], row['target_id'], row['action']))
        
        return actions
    
    def create_video_frame(self, frame_number):
        """
        Create a single video frame showing mouse positions and actions.
        
        Args:
            frame_number (int): The frame number to create
            
        Returns:
            numpy.ndarray: The frame as a numpy array
        """
        # Create a white background
        frame = np.ones((500, 800, 3), dtype=np.uint8) * 255
        
        # Get data for this frame
        frame_data = self.tracking_df[self.tracking_df['video_frame'] == frame_number]
        
        # Calculate coordinate scaling
        if not frame_data.empty:
            x_coords = frame_data['x'].dropna()
            y_coords = frame_data['y'].dropna()
            
            if not x_coords.empty and not y_coords.empty:
                min_x, max_x = x_coords.min(), x_coords.max()
                min_y, max_y = y_coords.min(), y_coords.max()
                
                # Add padding and scale to fit the frame
                padding = 50
                scale_x = (800 - 2 * padding) / (max_x - min_x + 1) if max_x > min_x else 1
                scale_y = (500 - 2 * padding) / (max_y - min_y + 1) if max_y > min_y else 1
                
                # Use the smaller scale to maintain aspect ratio
                scale = min(scale_x, scale_y)
                
                # Calculate offset to center the mice
                offset_x = padding + (800 - 2 * padding - (max_x - min_x) * scale) / 2
                offset_y = padding + (500 - 2 * padding - (max_y - min_y) * scale) / 2
                
                # Function to transform coordinates
                def transform_coords(x, y):
                    new_x = int((x - min_x) * scale + offset_x)
                    new_y = int((y - min_y) * scale + offset_y)
                    return new_x, new_y
        
        # Get data for this frame
        frame_data = self.tracking_df[self.tracking_df['video_frame'] == frame_number]
        
        # Draw each mouse
        for mouse_id in self.unique_mice:
            mouse_data = frame_data[frame_data['mouse_id'] == mouse_id]
            
            if mouse_data.empty:
                continue
                
            color = self.mouse_colors.get(mouse_id, (0, 0, 0))  # Black if unknown mouse
            
            # Draw body parts
            body_points = {}
            for _, row in mouse_data.iterrows():
                if row['bodypart'] in self.body_parts:
                    x, y = row['x'], row['y']
                    
                    # Transform coordinates
                    if not frame_data.empty and 'transform_coords' in locals():
                        x, y = transform_coords(x, y)
                    else:
                        x, y = int(x), int(y)
                    
                    body_points[row['bodypart']] = (x, y)
                    
                    # Draw body part
                    cv2.circle(frame, (x, y), 5, color, -1)
                    cv2.putText(frame, row['bodypart'], (x + 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            
            # Draw body lines
            if 'nose' in body_points and 'body_center' in body_points:
                cv2.line(frame, body_points['nose'], body_points['body_center'], color, 2)
            if 'body_center' in body_points and 'tail_base' in body_points:
                cv2.line(frame, body_points['body_center'], body_points['tail_base'], color, 2)
        
        # Add actions
        actions = self.get_actions_for_frame(frame_number)
        y_pos = 30
        for agent_id, target_id, action in actions:
            text = f"Action: {action} (Agent: {agent_id}, Target: {target_id})"
            cv2.putText(frame, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            y_pos += 20
        
        # Add frame number
        cv2.putText(frame, f"Frame: {frame_number}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        return frame
    
    def generate_video(self, output_path, fps=10):
        """
        Generate the full video.
        
        Args:
            output_path (str): Path to save the output video
            fps (int): Frames per second for the output video
        """
        # Create the first frame to get dimensions
        first_frame = self.create_video_frame(self.unique_frames[0])
        height, width, _ = first_frame.shape
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Write frames
        for frame_number in tqdm(self.unique_frames[:10000], desc="Generating video"):
            frame = self.create_video_frame(frame_number)
            video_writer.write(frame)
        
        # Release resources
        video_writer.release()
        print(f"Video saved to: {output_path}")


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate video from mouse behavior data')
    parser.add_argument('--tracking', required=True, help='Path to tracking data parquet file')
    parser.add_argument('--annotation', help='Path to annotation data parquet file (optional)')
    parser.add_argument('--output', required=True, help='Path to output video file (mp4)')
    parser.add_argument('--fps', type=int, default=10, help='Frames per second')
    
    args = parser.parse_args()
    
    # Create video generator
    generator = MouseBehaviorVideoGenerator(args.tracking, args.annotation)
    
    # Generate video
    generator.generate_video(args.output, args.fps)