"""
extract_frames.py
-----------------
CCTV Videos నుండి frames extract చేస్తుంది.

Usage:
    python extract_frames.py --video videos/sample.mp4 --output frames/ --fps 1
    python extract_frames.py --all_videos videos/ --output frames/ --fps 1
"""

import cv2
import os
import argparse
from pathlib import Path


def extract_frames_from_video(video_path: str, output_dir: str, fps_interval: int = 1):
    """
    ఒక video నుండి frames extract చేస్తుంది.

    Args:
        video_path   : Input video file path
        output_dir   : Frames save అయ్యే folder
        fps_interval : ప్రతి N seconds కి ఒక frame తీస్తుంది (default: 1 sec కి ఒకటి)
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)

    if not video_path.exists():
        print(f"[ERROR] Video file కనిపించలేదు: {video_path}")
        return 0

    # Video పేరు తో subfolder create చేయడం
    video_name = video_path.stem
    save_dir = output_dir / video_name
    save_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"[ERROR] Video open చేయలేకపోయాం: {video_path}")
        return 0

    total_fps = cap.get(cv2.CAP_PROP_FPS)          # Video FPS
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / total_fps if total_fps > 0 else 0

    # ప్రతి N seconds కి ఒక frame తీయాలి
    frame_interval = max(1, int(total_fps * fps_interval))

    print(f"\n[INFO] Video: {video_path.name}")
    print(f"[INFO] Total Frames: {total_frames}, FPS: {total_fps:.1f}, Duration: {duration_sec:.1f} sec")
    print(f"[INFO] ప్రతి {fps_interval} second(s) కి ఒక frame తీస్తున్నాం")
    print(f"[INFO] Save Path: {save_dir}")

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # frame_interval కి ఒకసారి save చేయడం
        if frame_count % frame_interval == 0:
            frame_filename = save_dir / f"frame_{saved_count:06d}.jpg"
            cv2.imwrite(str(frame_filename), frame)
            saved_count += 1

            # Progress print చేయడం
            if saved_count % 50 == 0:
                print(f"[INFO] {saved_count} frames saved...")

        frame_count += 1

    cap.release()
    print(f"[SUCCESS] {saved_count} frames saved → {save_dir}")
    return saved_count


def extract_all_videos(videos_dir: str, output_dir: str, fps_interval: int = 1):
    """
    ఒక folder లో ఉన్న అన్ని videos నుండి frames తీస్తుంది.
    """
    videos_dir = Path(videos_dir)
    supported_formats = [".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"]

    video_files = [
        f for f in videos_dir.iterdir()
        if f.suffix.lower() in supported_formats
    ]

    if not video_files:
        print(f"[ERROR] {videos_dir} లో videos కనిపించలేదు!")
        return

    print(f"[INFO] మొత్తం {len(video_files)} videos కనిపించాయి")

    total_saved = 0
    for i, video_file in enumerate(video_files, 1):
        print(f"\n{'='*50}")
        print(f"[{i}/{len(video_files)}] Processing: {video_file.name}")
        count = extract_frames_from_video(str(video_file), output_dir, fps_interval)
        total_saved += count

    print(f"\n{'='*50}")
    print(f"[DONE] మొత్తం {total_saved} frames extract అయ్యాయి → {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="CCTV Videos నుండి Frames Extract చేయడం"
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--video",
        type=str,
        help="ఒక్క video file path (e.g., videos/cctv1.mp4)"
    )
    group.add_argument(
        "--all_videos",
        type=str,
        help="Videos ఉన్న folder path (e.g., videos/)"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="frames",
        help="Frames save చేయాల్సిన folder (default: frames/)"
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="ప్రతి N seconds కి ఒక frame తీయడం (default: 1.0)"
    )

    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    if args.video:
        extract_frames_from_video(args.video, args.output, args.fps)
    else:
        extract_all_videos(args.all_videos, args.output, args.fps)


if __name__ == "__main__":
    main()
