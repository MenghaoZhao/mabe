# Mouse Behavior Video Generator

This script generates videos from mouse behavior tracking data, visualizing mouse positions and actions per frame.

## Features
- Visualizes mouse body parts (nose, ears, body center, tail base)
- Connects body parts to show mouse posture
- Displays current frame number
- Overlays action annotations (if annotation data is provided)
- Supports multiple mice with different colors

## Prerequisites
- Python 3.6+
- Required libraries: pandas, cv2, numpy, tqdm

Install dependencies:
```bash
pip install pandas opencv-python numpy tqdm
```

## Usage
```bash
python video_generator.py --tracking <tracking_data_path> --annotation <annotation_data_path> --output <output_video_path> --fps <fps>
```

### Arguments
- `--tracking`: Path to tracking data parquet file (required)
- `--annotation`: Path to annotation data parquet file (optional)
- `--output`: Path to save output video (required)
- `--fps`: Frames per second (default: 10)

## Example
```bash
python video_generator.py --tracking train_tracking/CRIM13/1009459450.parquet --annotation train_annotation/CRIM13/1009459450.parquet --output mouse_behavior.mp4 --fps 15
```

## Output Description
The generated video will show:
- Black background with mouse positions
- Different colors for each mouse
- Circles and labels for body parts
- Lines connecting body parts to show posture
- Frame number at the top-left
- Actions occurring in the current frame (if annotations are provided)

## Notes
- Ensure the tracking and annotation files correspond to the same video
- The script will process all frames in the tracking data
- Adjust FPS to match the original video speed for better visualization
