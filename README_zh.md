# glass_sam3_labeling

面向无人机或通用图像中**玻璃 / 透明目标**的交互式 **mask 标注**工具集，通过 [Ultralytics SAM](https://docs.ultralytics.com/models/sam/) 加载 **SAM 3** 风格权重（常见文件名为 `sam3.pt`）。

**语言：** 本文档为简体中文；英文说明见 [README.md](README.md)。

若作为**独立** GitHub 仓库发布：建议将本目录从大仓中复制到单独路径后，于目录内执行 `git init` 并关联远端再推送（避免嵌套 `.git` 与大仓冲突）。

## 功能一览

| 脚本 | 作用 |
|------|------|
| [`scripts/sam3_image_mask_gui.py`](scripts/sam3_image_mask_gui.py) | 正负点交互分割；导出 `mask/` 与 `mask_preview/`；支持断点续标。 |
| [`scripts/brush_image_mask_gui.py`](scripts/brush_image_mask_gui.py) | 纯画笔 / 多边形 / 泛洪填充；可按 **`g`** 将 SAM3 文本提示（如 `glass`）与当前 mask **取并集** 做预标注。 |
| [`scripts/extract_video_frame_pairs.py`](scripts/extract_video_frame_pairs.py) | 从目录内 MP4 按间隔抽帧对，便于构数据集。 |
| [`scripts/sam3_video_semantic_glass.py`](scripts/sam3_video_semantic_glass.py) | 使用 `SAM3VideoSemanticPredictor` 做视频语义分割示例。 |
| [`scripts/sam3_video_point_track.py`](scripts/sam3_video_point_track.py) | 首帧点选 + 全视频 `track`。 |
| [`scripts/verify_sam3_load.py`](scripts/verify_sam3_load.py) | 检查 Torch/CUDA 并尝试加载权重。 |

## 数据目录约定

```text
your_dataset/
├── image/
│   ├── 001.jpg
│   └── ...
└── mask/          # 自动创建；单通道 PNG（0/255）
```

`mask_preview/` 与 `mask/` 同级，用于快速肉眼看叠加效果。

## 安装

```bash
cd glass_sam3_labeling
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

若只使用画笔工具、**不需要**按 **`g`** 做 SAM3 预标注，可改用精简依赖 [`requirements-brush-lite.txt`](requirements-brush-lite.txt)（仅 numpy 与 OpenCV）。

将 **`sam3.pt`** 放到 [`weights/`](weights/)，说明见 [`weights/README.md`](weights/README.md)。若本地无文件且可联网，GUI 脚本会尝试按内置逻辑自动拉取权重（仍以你环境网络策略为准）。

## 快速命令

**点选式 SAM3 标注**

```bash
python scripts/sam3_image_mask_gui.py --data_root 你的数据集根目录 --model weights/sam3.pt
```

**画笔标注（可选 SAM3 预标）**

```bash
python scripts/brush_image_mask_gui.py --data_root 你的数据集根目录 --sam3_model weights/sam3.pt --sam3_text glass
```

**视频抽帧对**

```bash
python scripts/extract_video_frame_pairs.py --input_dir 视频目录 --output_dir 输出图片目录 --interval 5
```

## SAM3 与许可

- 本仓库源码许可为 **MIT**（见 [`LICENSE`](LICENSE)）。
- **Ultralytics** 主体为 **AGPL-3.0**；若你将本工具与 Ultralytics 一并分发或作为网络服务提供，请自行评估合规性。
- 上游文档、社区权重镜像与引用建议见 [`REFERENCES.md`](REFERENCES.md)。

## 参与贡献

见 [`CONTRIBUTING.md`](CONTRIBUTING.md)。

## 免责声明

本仓库仅供研究与标注流程辅助；请自行核对权重来源、飞行与隐私等适用法规。
