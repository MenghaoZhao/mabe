import pandas as pd
import cv2
import numpy as np
import os
import logging
from tqdm import tqdm
import time
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MouseBehaviorVideoGenerator:
    """
    A class to generate videos from mouse behavior tracking data.
    
    This class takes mouse tracking data (positions of body parts) and optional
    annotation data (actions between mice) and generates a video visualization
    showing mouse positions and behaviors over time.
    
    Attributes:
        tracking_data_path (str): Path to the tracking data parquet file
        annotation_data_path (str): Path to the annotation data parquet file (optional)
        tracking_df (pd.DataFrame): Loaded tracking data
        annotation_df (pd.DataFrame): Loaded annotation data
        unique_frames (list): Sorted list of unique frame numbers
        unique_mice (list): Sorted list of unique mouse IDs
        body_parts (list): List of body parts to visualize
        mouse_colors (dict): Color mapping for each mouse
    """
    
    def __init__(self, tracking_data_path, annotation_data_path=None):
        """
        Initialize the video generator.
        
        Args:
            tracking_data_path (str): Path to the tracking data parquet file
            annotation_data_path (str, optional): Path to the annotation data parquet file
            
        Raises:
            FileNotFoundError: If tracking data file doesn't exist
            pd.errors.EmptyDataError: If tracking data is empty
        """
        logger.info(f"Initializing MouseBehaviorVideoGenerator...")
        logger.info(f"Tracking data path: {tracking_data_path}")
        logger.info(f"Annotation data path: {annotation_data_path}")
        
        # Validate input files
        if not os.path.exists(tracking_data_path):
            logger.error(f"Tracking data file not found: {tracking_data_path}")
            raise FileNotFoundError(f"Tracking data file not found: {tracking_data_path}")
            
        self.tracking_data_path = tracking_data_path
        self.annotation_data_path = annotation_data_path
        
        # Load tracking data
        logger.info("Loading tracking data...")
        start_time = time.time()
        self.tracking_df = pd.read_parquet(tracking_data_path)
        load_time = time.time() - start_time
        logger.info(f"Tracking data loaded successfully in {load_time:.2f} seconds")
        logger.info(f"Tracking data shape: {self.tracking_df.shape}")
        logger.info(f"Tracking data columns: {list(self.tracking_df.columns)}")
        
        # Load annotation data if provided
        self.annotation_df = None
        if annotation_data_path:
            if os.path.exists(annotation_data_path):
                logger.info("Loading annotation data...")
                start_time = time.time()
                self.annotation_df = pd.read_parquet(annotation_data_path)
                load_time = time.time() - start_time
                logger.info(f"Annotation data loaded successfully in {load_time:.2f} seconds")
                logger.info(f"Annotation data shape: {self.annotation_df.shape}")
                logger.info(f"Annotation data columns: {list(self.annotation_df.columns)}")
            else:
                logger.warning(f"Annotation data file not found: {annotation_data_path}")
        
        # Get unique video frames
        logger.info("Extracting unique frames and mice...")
        self.unique_frames = sorted(self.tracking_df['video_frame'].unique())
        logger.info(f"Total unique frames: {len(self.unique_frames)}")
        logger.info(f"Frame range: {self.unique_frames[0]} to {self.unique_frames[-1]}")
        
        # Get unique mouse IDs
        self.unique_mice = sorted(self.tracking_df['mouse_id'].unique())
        logger.info(f"Total unique mice: {len(self.unique_mice)}")
        logger.info(f"Mouse IDs: {self.unique_mice}")
        
        # Body parts to visualize
        self.body_parts = ['body_center', 'ear_left', 'ear_right', 'nose', 'tail_base']
        logger.info(f"Body parts to visualize: {self.body_parts}")
        
        # Define colors for each mouse
        self.mouse_colors = {
            1: (0, 255, 0),    # Green
            2: (255, 0, 0),    # Red
            3: (0, 0, 255),    # Blue
            4: (255, 255, 0),  # Yellow
            5: (255, 0, 255),  # Magenta
            6: (0, 255, 255),  # Cyan
        }
        logger.info(f"Mouse color mapping: {self.mouse_colors}")
        
        logger.info("MouseBehaviorVideoGenerator initialized successfully!")
    
    def get_actions_for_frame(self, frame_number):
        """
        Get all actions occurring in a specific frame.
        
        This method checks the annotation data to find all actions that are
        active in the specified frame number.
        
        Args:
            frame_number (int): The frame number to check
            
        Returns:
            list: List of actions in the format (agent_id, target_id, action)
            
        Example:
            >>> actions = generator.get_actions_for_frame(100)
            >>> print(actions)
            [('mouse1', 'mouse2', 'approach'), ('mouse2', 'mouse1', 'sniff')]
        """
        logger.debug(f"Getting actions for frame {frame_number}")
        
        if self.annotation_df is None:
            logger.debug("No annotation data available")
            return []
        
        actions = []
        for _, row in self.annotation_df.iterrows():
            # Check if the action is active in this frame
            if row['start_frame'] <= frame_number <= row['stop_frame']:
                actions.append((row['agent_id'], row['target_id'], row['action']))
                logger.debug(f"Found action: {row['action']} between {row['agent_id']} and {row['target_id']}")
        
        logger.debug(f"Total actions in frame {frame_number}: {len(actions)}")
        return actions
    
    def create_video_frame(self, frame_number):
        """
        Create a single video frame showing mouse positions and actions.
        
        This method creates a visualization of mouse positions for a specific frame,
        including body parts, connections between body parts, and any active actions.
        
        Args:
            frame_number (int): The frame number to create
            
        Returns:
            numpy.ndarray: The frame as a numpy array
            
        Note:
            - Uses white background for better visibility
            - Automatically scales and centers the mice positions
            - Draws body parts as colored circles
            - Connects body parts with lines to show posture
            - Displays actions as text overlay
        """
        logger.debug(f"Creating frame {frame_number}")
        
        # Create a white background for better visibility
        frame = np.ones((500, 800, 3), dtype=np.uint8) * 255
        
        # Get data for this frame
        frame_data = self.tracking_df[self.tracking_df['video_frame'] == frame_number]
        
        if frame_data.empty:
            logger.warning(f"No data found for frame {frame_number}")
            # Add frame number even if no data
            cv2.putText(frame, f"Frame: {frame_number} (No data)", (10, 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            return frame
        
        # Calculate coordinate scaling to center and scale the mice
        x_coords = frame_data['x'].dropna()
        y_coords = frame_data['y'].dropna()
        
        if not x_coords.empty and not y_coords.empty:
            min_x, max_x = x_coords.min(), x_coords.max()
            min_y, max_y = y_coords.min(), y_coords.max()
            
            logger.debug(f"Coordinate range - X: {min_x:.1f} to {max_x:.1f}, Y: {min_y:.1f} to {max_y:.1f}")
            
            # Add padding and scale to fit the frame
            padding = 50
            scale_x = (800 - 2 * padding) / (max_x - min_x + 1) if max_x > min_x else 1
            scale_y = (500 - 2 * padding) / (max_y - min_y + 1) if max_y > min_y else 1
            
            # Use the smaller scale to maintain aspect ratio
            scale = min(scale_x, scale_y)
            
            # Calculate offset to center the mice
            offset_x = padding + (800 - 2 * padding - (max_x - min_x) * scale) / 2
            offset_y = padding + (500 - 2 * padding - (max_y - min_y) * scale) / 2
            
            logger.debug(f"Scaling parameters - Scale: {scale:.2f}, Offset X: {offset_x:.1f}, Offset Y: {offset_y:.1f}")
            
            # Function to transform coordinates
            def transform_coords(x, y):
                new_x = int((x - min_x) * scale + offset_x)
                new_y = int((y - min_y) * scale + offset_y)
                return new_x, new_y
        else:
            logger.warning(f"No valid coordinates found for frame {frame_number}")
            transform_coords = None
        
        # Draw each mouse
        for mouse_id in self.unique_mice:
            mouse_data = frame_data[frame_data['mouse_id'] == mouse_id]
            
            if mouse_data.empty:
                logger.debug(f"No data for mouse {mouse_id} in frame {frame_number}")
                continue
                
            color = self.mouse_colors.get(mouse_id, (0, 0, 0))  # Black if unknown mouse
            logger.debug(f"Drawing mouse {mouse_id} with color {color}")
            
            # Draw body parts
            body_points = {}
            for _, row in mouse_data.iterrows():
                if row['bodypart'] in self.body_parts:
                    x, y = row['x'], row['y']
                    
                    # Transform coordinates if transformation function is available
                    if transform_coords is not None:
                        x, y = transform_coords(x, y)
                    else:
                        x, y = int(x), int(y)
                    
                    body_points[row['bodypart']] = (x, y)
                    
                    # Draw body part as a circle
                    cv2.circle(frame, (x, y), 5, color, -1)
                    
                    # Add label next to the body part
                    cv2.putText(frame, row['bodypart'], (x + 10, y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
                    
                    logger.debug(f"Drew {row['bodypart']} at ({x}, {y})")
            
            # Draw body lines to connect body parts
            if 'nose' in body_points and 'body_center' in body_points:
                cv2.line(frame, body_points['nose'], body_points['body_center'], color, 2)
                logger.debug(f"Connected nose to body_center for mouse {mouse_id}")
            
            if 'body_center' in body_points and 'tail_base' in body_points:
                cv2.line(frame, body_points['body_center'], body_points['tail_base'], color, 2)
                logger.debug(f"Connected body_center to tail_base for mouse {mouse_id}")
        
        # Add actions information
        actions = self.get_actions_for_frame(frame_number)
        y_pos = 30
        for i, (agent_id, target_id, action) in enumerate(actions):
            text = f"Action {i+1}: {action} (Agent: {agent_id}, Target: {target_id})"
            cv2.putText(frame, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            y_pos += 20
        
        # Add frame number at the top
        cv2.putText(frame, f"Frame: {frame_number}", (10, 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        logger.debug(f"Frame {frame_number} created successfully")
        return frame
    
    def generate_video(self, output_path, fps=10):
        """
        Generate the full video.
        
        This method creates a complete video by generating individual frames
        for all available frames in the tracking data.
        
        Args:
            output_path (str): Path to save the output video
            fps (int): Frames per second for the output video
            
        Raises:
            IOError: If video writer cannot be created
            ValueError: If fps is not positive
            
        Example:
            >>> generator = MouseBehaviorVideoGenerator('tracking.parquet')
            >>> generator.generate_video('output.mp4', fps=15)
            Video saved to: output.mp4
        """
        logger.info(f"Starting video generation...")
        logger.info(f"Output path: {output_path}")
        logger.info(f"FPS: {fps}")
        
        # Validate parameters
        if fps <= 0:
            logger.error(f"Invalid FPS value: {fps}")
            raise ValueError(f"FPS must be positive, got {fps}")
        
        # Create the first frame to get dimensions
        logger.info("Creating first frame to get dimensions...")
        try:
            first_frame = self.create_video_frame(self.unique_frames[0])
            height, width, _ = first_frame.shape
            logger.info(f"Frame dimensions: {width}x{height}")
        except Exception as e:
            logger.error(f"Failed to create first frame: {str(e)}")
            raise
        
        # Create video writer
        logger.info("Creating video writer...")
        try:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            if not video_writer.isOpened():
                logger.error("Failed to open video writer")
                raise IOError("Failed to open video writer")
                
            logger.info("Video writer created successfully")
        except Exception as e:
            logger.error(f"Failed to create video writer: {str(e)}")
            raise
        
        # Write frames
        total_frames = len(self.unique_frames)
        logger.info(f"Starting to write {total_frames} frames...")
        start_time = time.time()
        
        # Process frames with progress bar
        for i, frame_number in enumerate(tqdm(self.unique_frames, desc="Generating video")):
            try:
                frame = self.create_video_frame(frame_number)
                video_writer.write(frame)
                
                # Log progress every 100 frames
                if (i + 1) % 100 == 0:
                    elapsed = time.time() - start_time
                    frames_per_second = (i + 1) / elapsed
                    remaining_time = (total_frames - i - 1) / frames_per_second
                    logger.info(f"Processed {i+1}/{total_frames} frames "
                              f"({(i+1)/total_frames*100:.1f}%) - "
                              f"ETA: {remaining_time:.1f}s")
                    
            except Exception as e:
                logger.error(f"Error processing frame {frame_number}: {str(e)}")
                # Continue with next frame instead of failing completely
                continue
        
        # Release resources
        video_writer.release()
        
        total_time = time.time() - start_time
        logger.info(f"Video generation completed in {total_time:.2f} seconds")
        logger.info(f"Average processing speed: {total_frames/total_time:.2f} frames/second")
        print(f"Video saved to: {output_path}")
    
    def get_data_summary(self):
        """
        Get a summary of the loaded data.
        
        Returns:
            dict: Summary information about the data
        """
        summary = {
            'tracking_file': self.tracking_data_path,
            'annotation_file': self.annotation_data_path,
            'total_frames': len(self.unique_frames),
            'total_mice': len(self.unique_mice),
            'mouse_ids': self.unique_mice,
            'body_parts': self.body_parts,
            'has_annotations': self.annotation_df is not None
        }
        
        if self.annotation_df is not None:
            summary['total_actions'] = len(self.annotation_df)
            summary['action_types'] = self.annotation_df['action'].unique().tolist()
        
        return summary


def main():
    """
    Main function to run the video generator from command line.
    
    This function handles command line arguments and creates the video generator.
    """
    logger.info("Mouse Behavior Video Generator - Starting main function")
    
    # Create argument parser
    parser = argparse.ArgumentParser(
        description='Generate video from mouse behavior data',
        epilog='Example: python video_generator.py --tracking tracking.parquet --annotation annotation.parquet --output output.mp4'
    )
    
    # Add arguments
    parser.add_argument(
        '--tracking', 
        required=True, 
        help='Path to tracking data parquet file'
    )
    
    parser.add_argument(
        '--annotation', 
        help='Path to annotation data parquet file (optional)'
    )
    
    parser.add_argument(
        '--output', 
        required=True, 
        help='Path to output video file (mp4)'
    )
    
    parser.add_argument(
        '--fps', 
        type=int, 
        default=10, 
        help='Frames per second (default: 10)'
    )
    
    parser.add_argument(
        '--log-level',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help='Logging level (default: INFO)'
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    # Set logging level
    logger.setLevel(getattr(logging, args.log_level))
    
    logger.info(f"Command line arguments parsed successfully")
    logger.info(f"Tracking file: {args.tracking}")
    logger.info(f"Annotation file: {args.annotation}")
    logger.info(f"Output file: {args.output}")
    logger.info(f"FPS: {args.fps}")
    logger.info(f"Log level: {args.log_level}")
    
    try:
        # Create video generator
        logger.info("Creating video generator...")
        generator = MouseBehaviorVideoGenerator(args.tracking, args.annotation)
        
        # Get and display data summary
        summary = generator.get_data_summary()
        logger.info("Data Summary:")
        logger.info(f"  - Total frames: {summary['total_frames']}")
        logger.info(f"  - Total mice: {summary['total_mice']}")
        logger.info(f"  - Mouse IDs: {summary['mouse_ids']}")
        logger.info(f"  - Has annotations: {summary['has_annotations']}")
        
        if summary['has_annotations']:
            logger.info(f"  - Total actions: {summary['total_actions']}")
            logger.info(f"  - Action types: {summary['action_types']}")
        
        # Generate video
        logger.info("Starting video generation...")
        generator.generate_video(args.output, args.fps)
        
        logger.info("Video generation completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during video generation: {str(e)}")
        logger.error(f"Error type: {type(e).__name__}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise


if __name__ == "__main__":
    main()