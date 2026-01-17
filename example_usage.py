"""
使用示例：生成小鼠行为视频
"""

from generate_video import MouseVideoGenerator

def example_1_basic():
    """基础用法：生成完整视频"""
    print("示例1: 生成完整视频")
    
    tracking_path = "H:\kaggle\MABe-mouse-behavior-detection/train_tracking/AdaptableSnail/878123481.parquet"
    annotation_path = "H:\kaggle\MABe-mouse-behavior-detection/train_annotation/AdaptableSnail/878123481.parquet"
    
    generator = MouseVideoGenerator(tracking_path, annotation_path)
    generator.load_data()
    
    generator.generate_video(
        output_path="output/basic_video.mp4",
        start_frame=0,
        end_frame=1000,  # 只生成前1000帧
        fps=30,
        width=800,
        height=600
    )

def example_2_custom_range():
    """自定义帧范围"""
    print("\n示例2: 自定义帧范围")
    
    tracking_path = "H:\kaggle\MABe-mouse-behavior-detection/train_tracking/AdaptableSnail/878123481.parquet"
    annotation_path = "H:\kaggle\MABe-mouse-behavior-detection/train_annotation/AdaptableSnail/878123481.parquet"
    
    generator = MouseVideoGenerator(tracking_path, annotation_path)
    generator.load_data()
    
    # 只生成特定范围内的帧
    generator.generate_video(
        output_path="output/range_video.mp4",
        start_frame=500,
        end_frame=1500,
        fps=30,
        show_actions=True
    )

def example_3_no_actions():
    """不显示动作，只显示身体位置"""
    print("\n示例3: 只显示身体位置")
    
    tracking_path = "H:\kaggle\MABe-mouse-behavior-detection/train_tracking/AdaptableSnail/878123481.parquet"
    
    generator = MouseVideoGenerator(tracking_path)
    generator.load_data()
    
    generator.generate_video(
        output_path="output/no_actions_video.mp4",
        start_frame=0,
        end_frame=500,
        fps=30,
        show_actions=False
    )

def example_4_larger_video():
    """生成更高分辨率的视频"""
    print("\n示例4: 高分辨率视频")
    
    tracking_path = "H:\kaggle\MABe-mouse-behavior-detection/train_tracking/AdaptableSnail/878123481.parquet"
    annotation_path = "H:\kaggle\MABe-mouse-behavior-detection/train_annotation/AdaptableSnail/878123481.parquet"
    
    generator = MouseVideoGenerator(tracking_path, annotation_path)
    generator.load_data()
    
    generator.generate_video(
        output_path="output/high_res_video.mp4",
        start_frame=0,
        end_frame=1000,
        fps=30,
        width=1280,
        height=720
    )

def example_5_specific_mouse_pair():
    """处理特定的小鼠对数据"""
    print("\n示例5: 处理特定视频")
    
    lab_id = "BoisterousParrot"
    video_id = "402963089"
    
    tracking_path = f"H:\kaggle\MABe-mouse-behavior-detection/train_tracking/{lab_id}/{video_id}.parquet"
    annotation_path = f"H:\kaggle\MABe-mouse-behavior-detection/train_annotation/{lab_id}/{video_id}.parquet"
    
    generator = MouseVideoGenerator(tracking_path, annotation_path)
    generator.load_data()
    
    generator.generate_video(
        output_path=f"output/{lab_id}_{video_id}_video.mp4",
        start_frame=0,
        end_frame=2000,
        fps=25  # 有些视频使用25fps
    )

if __name__ == "__main__":
    # 选择运行哪个示例
    example_1_basic()
    # example_2_custom_range()
    # example_3_no_actions()
    # example_4_larger_video()
    # example_5_specific_mouse_pair()
