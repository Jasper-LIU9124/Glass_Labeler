# glass_sam3_labeling

Interactive **mask labeling** for glass / transparent objects in drone or general imagery, built around **SAM 3** checkpoints via [Ultralytics SAM](https://docs.ultralytics.com/models/sam/).

**Languages:** this file is English — [简体中文说明见 README_zh.md](README_zh.md).

To publish **only** this folder as its own GitHub repository, copy `glass_sam3_labeling/` out of any parent mono-repo, `cd` into it, run `git init`, add a remote, and push (avoids nested-git issues).

## Features

| Script | Purpose |
|--------|---------|
| [`scripts/sam3_image_mask_gui.py`](scripts/sam3_image_mask_gui.py) | Point-based SAM3 segmentation; saves `mask/` + `mask_preview/`; resume progress. |
| [`scripts/brush_image_mask_gui.py`](scripts/brush_image_mask_gui.py) | Pure brush / polygon / flood-fill labeling; optional **`g`** key merges SAM3 text prompt (e.g. `glass`) with current mask. |
| [`scripts/extract_video_frame_pairs.py`](scripts/extract_video_frame_pairs.py) | Extract frame pairs from MP4 folders for dataset prep. |
| [`scripts/sam3_video_semantic_glass.py`](scripts/sam3_video_semantic_glass.py) | Video run with `SAM3VideoSemanticPredictor` + text prompts. |
| [`scripts/sam3_video_point_track.py`](scripts/sam3_video_point_track.py) | Click points on first frame, then `model.track` on full video. |
| [`scripts/verify_sam3_load.py`](scripts/verify_sam3_load.py) | Sanity check Torch/CUDA and load `sam3.pt`. |

## Dataset layout

```text
your_dataset/
├── image/
│   ├── 001.jpg
│   └── ...
└── mask/          # created automatically; PNG 0/255
```

Optional: `mask_preview/` is written next to `mask/` for quick QA overlays.

## Install

```bash
cd glass_sam3_labeling
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Brush-only workflow without the **`g`** SAM3 hotkey can use [`requirements-brush-lite.txt`](requirements-brush-lite.txt) instead (numpy + OpenCV only).

Place **`sam3.pt`** under [`weights/`](weights/) (see [`weights/README.md`](weights/README.md)). If the file is missing, the GUI tools try automatic download when possible (network required).

## Quick start

**SAM3 point labeler**

```bash
python scripts/sam3_image_mask_gui.py --data_root /path/to/your_dataset --model weights/sam3.pt
```

**Brush labeler (optional SAM3 pre-label on `g`)**

```bash
python scripts/brush_image_mask_gui.py --data_root /path/to/your_dataset --sam3_model weights/sam3.pt --sam3_text glass
```

**Video frame extraction**

```bash
python scripts/extract_video_frame_pairs.py --input_dir /path/to/videos --output_dir /path/to/frames --interval 5
```

## SAM3 / licensing

- This repo is **MIT** (see [`LICENSE`](LICENSE)).
- **Ultralytics** is **AGPL-3.0**. If you ship or SaaS-wrap Ultralytics together with these scripts, review compliance yourself.
- Third-party links and citation hints: [`REFERENCES.md`](REFERENCES.md).

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Disclaimer

Tools are provided as-is for research and labeling workflows. Verify model weights and downstream use (drones, privacy, aviation rules) under your local regulations.
