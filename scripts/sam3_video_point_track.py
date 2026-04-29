"""
Interactive first-frame point selection, then SAM track on video.
在第一帧点选目标后，对整段视频做 SAM track（Ultralytics API）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch
from ultralytics import SAM

clicked_points: list[list[int]] = []
scale = 1.0


def make_mouse_callback():
    def mouse_callback(event, x, y, flags, param):
        global scale
        if event == cv2.EVENT_LBUTTONDOWN:
            orig_x = int(x / scale)
            orig_y = int(y / scale)
            clicked_points.append([orig_x, orig_y])
            cv2.circle(param, (x, y), 5, (0, 0, 255), -1)
            cv2.imshow("Select target (Q to start track)", param)
            print(f"display [{x}, {y}] -> orig [{orig_x}, {orig_y}]")

    return mouse_callback


def main() -> None:
    global scale, clicked_points
    p = argparse.ArgumentParser(description="Pick points on first frame, then SAM video track.")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "weights" / "sam3.pt",
    )
    p.add_argument("--save_dir", type=Path, default=Path("mask_video"))
    p.add_argument("--run_name", type=str, default="glass_tracking")
    p.add_argument("--display_width", type=int, default=1000)
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--no_half", action="store_true", help="Disable FP16")
    args = p.parse_args()

    model_path = args.model.resolve()
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}")

    clicked_points = []
    cap = cv2.VideoCapture(str(args.video.resolve()))
    ret, first_frame = cap.read()
    cap.release()
    if not ret:
        raise SystemExit("Cannot read first frame from video.")

    h, w = first_frame.shape[:2]
    scale = args.display_width / float(w)
    display_h = int(h * scale)
    display_img = cv2.resize(first_frame, (args.display_width, display_h))

    win = "Select target (Q to start track)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, make_mouse_callback(), param=display_img)
    print(f"Resolution {w}x{h}, scale {scale:.3f}. Click targets, then press Q.")

    while True:
        cv2.imshow(win, display_img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()

    if not clicked_points:
        print("No points selected; exit.")
        return

    args.save_dir.mkdir(parents=True, exist_ok=True)
    use_half = not args.no_half
    model = SAM(str(model_path))
    labels = [1] * len(clicked_points)
    results = model.track(
        source=str(args.video.resolve()),
        points=clicked_points,
        labels=labels,
        conf=args.conf,
        imgsz=args.imgsz,
        half=use_half,
        save=True,
        project=str(args.save_dir.resolve()),
        name=args.run_name,
        stream=True,
    )

    print("Tracking...")
    for i, _ in enumerate(results):
        if i % 20 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Done. Outputs: {args.save_dir.resolve() / args.run_name}")


if __name__ == "__main__":
    main()
