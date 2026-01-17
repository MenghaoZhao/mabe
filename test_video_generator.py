import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from mouse_video_generator import MouseVideoGenerator


def test_basic_generation():
    print("=" * 60)
    print("Test 1: Basic video generation without annotations")
    print("=" * 60)
    
    generator = MouseVideoGenerator(
        tracking_data_path="train_tracking/AdaptableSnail",
        annotation_data_path="train_annotation",
        frame_width=800,
        frame_height=600,
        fps=10
    )
    
    generator.generate_video_from_tracking_file(
        tracking_file_name="878123481.parquet",
        output_video_path="test_video_basic.mp4",
        start_frame=0,
        end_frame=1000
    )
    
    print("\n✓ Test 1 completed successfully!\n")


def test_with_annotations():
    print("=" * 60)
    print("Test 2: Video generation with annotations")
    print("=" * 60)
    
    generator = MouseVideoGenerator(
        tracking_data_path="train_tracking",
        annotation_data_path="train_annotation",
        frame_width=800,
        frame_height=600,
        fps=10
    )
    
    generator.generate_video(
        lab_id="AdaptableSnail",
        video_id=878123481,
        output_video_path="test_video_with_annotations.mp4",
        start_frame=0,
        end_frame=500
    )
    
    print("\n✓ Test 2 completed successfully!\n")


def test_custom_settings():
    print("=" * 60)
    print("Test 3: Video generation with custom settings")
    print("=" * 60)
    
    generator = MouseVideoGenerator(
        tracking_data_path="train_tracking/AdaptableSnail",
        frame_width=1024,
        frame_height=768,
        fps=15
    )

    generator.generate_video_from_tracking_file(
        tracking_file_name="878123481.parquet",
        output_video_path="test_video_custom.mp4",
        start_frame=100,
        end_frame=300
    )
    
    print("\n✓ Test 3 completed successfully!\n")


if __name__ == "__main__":
    print("\nStarting Mouse Video Generator Tests...\n")
    
    try:
        test_basic_generation()
    except Exception as e:
        print(f"\n✗ Test 1 failed: {e}\n")
        import traceback
        traceback.print_exc()
    
    # try:
    #     test_with_annotations()
    # except Exception as e:
    #     print(f"\n✗ Test 2 failed: {e}\n")
    #     import traceback
    #     traceback.print_exc()
    
    # try:
    #     test_custom_settings()
    # except Exception as e:
    #     print(f"\n✗ Test 3 failed: {e}\n")
    #     import traceback
    #     traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)
