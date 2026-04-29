"""
Extract paired frames from videos (e.g. for optical flow or temporal datasets).
从视频中按间隔抽取帧对并保存为 PNG。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
from tqdm import tqdm


def process_videos(input_dir: Path, output_dir: Path, interval: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    video_files = sorted(
        f for f in os.listdir(input_dir) if f.lower().endswith(".mp4")
    )
    if not video_files:
        print(f"No MP4 files under: {input_dir}")
        return

    print(f"Found {len(video_files)} video(s).")

    for video_name in video_files:
        video_path = input_dir / video_name
        stem = Path(video_name).stem
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Cannot open: {video_name}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        pair_count = 0
        pbar = tqdm(total=max(total_frames, 1), desc=video_name, unit="frame")
        current_frame_idx = 0

        while current_frame_idx < total_frames - 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_idx)
            ret0, frame0 = cap.read()
            ret1, frame1 = cap.read()
            if ret0 and ret1:
                name0 = f"{stem}_{pair_count}_0.png"
                name1 = f"{stem}_{pair_count}_1.png"
                cv2.imwrite(str(output_dir / name0), frame0)
                cv2.imwrite(str(output_dir / name1), frame1)
                pair_count += 1
                current_frame_idx += interval
                pbar.update(interval)
            else:
                break

        cap.release()
        pbar.close()

    print(f"Done. Images saved to: {output_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description="Extract frame pairs from MP4 videos.")
    p.add_argument("--input_dir", type=Path, required=True, help="Directory containing .mp4 files")
    p.add_argument("--output_dir", type=Path, required=True, help="Output directory for PNG pairs")
    p.add_argument("--interval", type=int, default=5, help="Frame step between pair starts")
    args = p.parse_args()
    if args.interval < 1:
        raise SystemExit("--interval must be >= 1")
    process_videos(args.input_dir.resolve(), args.output_dir.resolve(), args.interval)


if __name__ == "__main__":
    main()
