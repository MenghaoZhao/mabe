#!/usr/bin/env python3
"""
小鼠行为视频生成工具 - 使用示例脚本

这个脚本演示了如何使用 MouseVideoGenerator 类来生成小鼠行为视频。
视频将显示小鼠的身体部位、连接线和当前正在进行的动作。
"""

import argparse
import os
from create_mouse_video import MouseVideoGenerator

def list_available_datasets():
    """列出可用的数据集"""
    tracking_dir = "train_tracking"
    if not os.path.exists(tracking_dir):
        print("错误: train_tracking 目录不存在")
        return
    
    print("可用的数据集:")
    print("=" * 50)
    
    # 遍历所有实验室ID
    for lab_id in sorted(os.listdir(tracking_dir)):
        lab_path = os.path.join(tracking_dir, lab_id)
        if not os.path.isdir(lab_path):
            continue
        
        # 获取该实验室下的所有视频ID
        video_files = [f for f in os.listdir(lab_path) if f.endswith(".parquet")]
        video_ids = [os.path.splitext(f)[0] for f in video_files]
        
        if video_ids:
            print(f"实验室 {lab_id}:")
            print(f"  视频数量: {len(video_ids)}")
            print(f"  视频ID示例: {video_ids[:3]}{'...' if len(video_ids) > 3 else ''}")
            print()

def main():
    parser = argparse.ArgumentParser(description='小鼠行为视频生成工具')
    
    parser.add_argument('--list', '-l', action='store_true', 
                        help='列出所有可用的数据集')
    
    parser.add_argument('--lab-id', '-L', required=False, 
                        help='实验室ID (例如: AdaptableSnail)')
    
    parser.add_argument('--video-id', '-V', required=False, 
                        help='视频ID (例如: 1643942986)')
    
    parser.add_argument('--output', '-o', default='mouse_behavior_output.mp4',
                        help='输出视频文件名 (默认: mouse_behavior_output.mp4)')
    
    parser.add_argument('--start-frame', '-s', type=int, default=None,
                        help='开始帧 (默认: 第一帧)')
    
    parser.add_argument('--end-frame', '-e', type=int, default=None,
                        help='结束帧 (默认: 最后一帧)')
    
    parser.add_argument('--max-frames', '-m', type=int, default=None,
                        help='最大帧数 (用于快速生成短视频)')
    
    parser.add_argument('--width', '-W', type=int, default=1280,
                        help='视频宽度 (默认: 1280)')
    
    parser.add_argument('--height', '-H', type=int, default=720,
                        help='视频高度 (默认: 720)')
    
    parser.add_argument('--fps', '-f', type=int, default=30,
                        help='视频帧率 (默认: 30)')
    
    args = parser.parse_args()
    
    # 如果用户要求列出数据集
    if args.list:
        list_available_datasets()
        return
    
    # 检查必要的参数
    if not args.lab_id or not args.video_id:
        print("错误: 必须提供 --lab-id 和 --video-id 参数")
        print("使用 --list 参数查看可用的数据集")
        return
    
    try:
        # 创建视频生成器
        print("初始化视频生成器...")
        generator = MouseVideoGenerator(args.lab_id, args.video_id, args.output)
        
        # 设置视频参数
        generator.video_width = args.width
        generator.video_height = args.height
        generator.frame_rate = args.fps
        
        # 生成视频
        print("\n开始生成视频...")
        generator.generate_video(
            start_frame=args.start_frame,
            end_frame=args.end_frame,
            max_frames=args.max_frames
        )
        
        print("\n视频生成成功!")
        print(f"输出文件: {args.output}")
        
    except Exception as e:
        print(f"错误: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("=" * 60)
    print("小鼠行为视频生成工具")
    print("=" * 60)
    print()
    main()