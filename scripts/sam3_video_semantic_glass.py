"""
Batch SAM3 video semantic segmentation (example: text prompt "glass window").
批量视频语义分割示例（依赖 Ultralytics SAM3VideoSemanticPredictor）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics.models.sam import SAM3VideoSemanticPredictor


def main() -> None:
    p = argparse.ArgumentParser(description="SAM3 video semantic segmentation with text prompt.")
    p.add_argument("--video", type=Path, required=True, help="Input video path")
    p.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "weights" / "sam3.pt",
        help="Path to sam3.pt",
    )
    p.add_argument("--save_dir", type=Path, default=Path("mask_video"), help="Project root for outputs")
    p.add_argument("--name", type=str, default="glass_segmentation", help="Run name under save_dir")
    p.add_argument("--text", type=str, nargs="+", default=["glass window"], help="Text prompts")
    p.add_argument("--conf", type=float, default=0.6)
    p.add_argument("--imgsz", type=int, default=320, help="Inference size (lower saves VRAM)")
    p.add_argument("--vid_stride", type=int, default=1, help="Process every Nth frame")
    p.add_argument(
        "--no_half",
        action="store_true",
        help="Disable FP16 (default: FP16 on GPU-friendly configs)",
    )
    args = p.parse_args()

    model_path = args.model.resolve()
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}. Place sam3.pt under weights/ or pass --model.")

    use_half = not args.no_half
    save_dir = args.save_dir.resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    overrides = dict(
        conf=args.conf,
        task="segment",
        mode="predict",
        imgsz=args.imgsz,
        model=str(model_path),
        half=use_half,
        save=True,
        vid_stride=args.vid_stride,
        project=str(save_dir),
        name=args.name,
    )

    predictor = SAM3VideoSemanticPredictor(overrides=overrides)
    results = predictor(source=str(args.video.resolve()), text=list(args.text), stream=True)

    for _ in results:
        pass

    print(f"Finished. Outputs under: {save_dir / args.name}")


if __name__ == "__main__":
    main()
