#!/usr/bin/env python3
"""
简单示例：生成小鼠行为视频

这个脚本提供了一个简单的接口来生成小鼠行为视频。
只需修改 lab_id 和 video_id 即可开始使用。
"""

from create_mouse_video import MouseVideoGenerator

# 配置参数（根据实际数据修改）
LAB_ID = "AdaptableSnail"  # 实验室ID
VIDEO_ID = 1643942986      # 视频ID
LAB_ID = 'BoisterousParrot'
VIDEO_ID = '402963089'
OUTPUT_VIDEO = "mouse_behavior_demo.mp4"  # 输出视频文件名
MAX_FRAMES = 500           # 生成的最大帧数（用于快速测试）


def main():
    print("=" * 60)
    print("小鼠行为视频生成工具 - 简单示例")
    print("=" * 60)
    print()
    
    try:
        # 创建视频生成器
        print("1. 初始化视频生成器...")
        generator = MouseVideoGenerator(LAB_ID, VIDEO_ID, OUTPUT_VIDEO)
        
        # 显示数据信息
        print(f"\n2. 数据信息:")
        print(f"   - 实验室ID: {LAB_ID}")
        print(f"   - 视频ID: {VIDEO_ID}")
        print(f"   - 老鼠数量: {len(generator.unique_mice)}")
        print(f"   - 身体部位: {len(generator.body_parts)}")
        print(f"   - 总帧数: {generator.tracking_data['video_frame'].nunique()}")
        print(f"   - 输出视频: {OUTPUT_VIDEO}")
        
        # 生成视频
        print(f"\n3. 开始生成视频 (最大 {MAX_FRAMES} 帧)...")
        generator.generate_video(start_frame=0,end_frame=1000)
        
        print(f"\n4. 视频生成完成!")
        print(f"   - 输出文件: {OUTPUT_VIDEO}")
        print(f"   - 视频尺寸: {generator.video_width}x{generator.video_height}")
        print(f"   - 帧率: {generator.frame_rate}fps")
        print(f"   - 时长: {MAX_FRAMES/generator.frame_rate:.2f}秒")
        
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        print("\n请检查以下事项:")
        print("1. 确保 LAB_ID 和 VIDEO_ID 参数正确")
        print("2. 确保数据文件存在于 train_tracking/ 和 train_annotation/ 目录中")
        print("3. 确保已安装所有依赖库: pandas, numpy, opencv-python, tqdm, pyarrow")
        print("\n使用 'python run_video_generator.py --list' 命令查看可用的数据集")


if __name__ == "__main__":
    main()