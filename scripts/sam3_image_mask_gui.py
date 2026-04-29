import argparse
import json
import os
from pathlib import Path

_QT_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts/dejavu",
    "/usr/share/fonts/truetype/liberation2",
]
for _font_dir in _QT_FONT_CANDIDATES:
    if Path(_font_dir).exists():
        os.environ.setdefault("QT_QPA_FONTDIR", _font_dir)
        break

import cv2
import numpy as np
from ultralytics import SAM
from ultralytics.utils.downloads import attempt_download_asset, safe_download


WINDOW_NAME = "SAM3 Image Mask Labeler"
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SAM3_FALLBACK_URLS = [
    "https://huggingface.co/1038lab/sam3/resolve/main/sam3.pt",
    "https://huggingface.co/1038lab/sam3/resolve/main/sam3.pt?download=true",
]
DEFAULT_SAM3_WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "sam3.pt"
HELP_LINES = [
    "Left click: positive point",
    "Right click: negative point",
    "Middle drag: pan canvas",
    "Mouse wheel: zoom in / out",
    "+/-: zoom in / out",
    "Left/Right arrow: prev / next",
    "z: undo last point",
    "b: previous image",
    "d: delete saved mask",
    "a: delete mask and go previous",
    "c: clear current points",
    "h: toggle help panel",
    "m: toggle mask overlay",
    "r: reset zoom / pan",
    "Auto resume: progress is saved",
    "s: save mask and next",
    "n: skip current image",
    "q: quit",
]
STATUS_BAR_HEIGHT = 52
POINT_TOGGLE_RADIUS = 18

def ensure_model_path(model_path):
    model_path = Path(model_path).expanduser()
    if model_path.exists():
        return model_path

    print(f"未找到本地 SAM 权重: {model_path}")
    print("正在尝试联网自动下载 `sam3.pt` ...")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    downloaded = attempt_download_asset(file=model_path.name, repo="ultralytics/assets")
    downloaded = Path(downloaded).expanduser()
    if downloaded.exists():
        print(f"已使用权重文件: {downloaded}")
        return downloaded

    if model_path.name == "sam3.pt":
        for url in SAM3_FALLBACK_URLS:
            try:
                print(f"内置资源未命中，尝试直链下载: {url}")
                safe_download(url=url, file=str(model_path), min_bytes=1e6, retry=3)
                if model_path.exists():
                    print(f"已下载权重文件: {model_path}")
                    return model_path
            except Exception as exc:
                print(f"下载失败: {exc}")

    raise FileNotFoundError(
        f"自动下载失败，请手动提供模型路径: {model_path}"
    )


class InteractiveMaskLabeler:
    def __init__(
        self,
        model_path,
        image_dir,
        mask_dir,
        display_width=1600,
        display_height=1000,
        memory_level=1.0,
        skip_existing=True,
        restart=False,
    ):
        model_path = ensure_model_path(model_path)
        self.model = SAM(str(model_path))
        self.predictor = None
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.preview_dir = self.mask_dir.parent / "mask_preview"
        self.progress_path = self.mask_dir.parent / ".sam3_labeler_progress.json"
        self.display_width = display_width
        self.display_height = display_height
        self.memory_level = max(1.0, float(memory_level))
        self.skip_existing = skip_existing
        self.restart = restart
        self.mask_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir.mkdir(parents=True, exist_ok=True)

        self.points = []
        self.labels = []
        self.current_image = None
        self.current_display = None
        self.current_image_path = None
        self.current_infer_image = None
        self.infer_scale_x = 1.0
        self.infer_scale_y = 1.0
        self.cached_neg_signature = tuple()
        self.cached_pos_signature = tuple()
        self.cached_local_masks = {}
        self.cached_merged_mask_infer = None
        self.loaded_mask = None
        self.current_mask = None
        self.scale = 1.0
        self.fit_scale = 1.0
        self.min_scale = 1.0
        self.max_scale = 3.0
        self.show_help = True
        self.show_mask = True
        self.viewport_x = 0
        self.viewport_y = 0
        self.is_panning = False
        self.pan_anchor = None
        self.pan_origin = None
        self.cursor_x = None
        self.cursor_y = None
        self.current_index = 0
        self.total_images = 0
        self.saved_mask_count = 0
        self.all_image_paths = []
        self.render_offset_x = 0
        self.render_offset_y = 0
        self.render_crop_w = 0
        self.render_crop_h = 0

    def run(self):
        image_paths = sorted(
            p for p in self.image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
        )
        if not image_paths:
            raise RuntimeError(f"在 {self.image_dir} 下未找到图片")
        self.all_image_paths = image_paths

        if self.skip_existing:
            image_paths = [
                p for p in image_paths
                if not (self.mask_dir / f"{p.stem}.png").exists()
            ]
            if not image_paths:
                print("所有图片都已有 mask，无需处理。")
                return
        self.total_images = len(image_paths)
        self.saved_mask_count = len(list(self.mask_dir.glob("*.png")))

        print(f"共找到 {len(image_paths)} 张图片")
        print(f"- 内存轻量级别 L: {self.memory_level:.2f} (1.0 表示不降采样)")
        print("操作说明：")
        print("- 左键: 添加正样本点")
        print("- 右键: 添加负样本点")
        print("- 中键拖动: 平移画布")
        print("- 鼠标滚轮: 缩放")
        print("- +/-: 缩放")
        print("- 左右方向键: 上一张 / 下一张")
        print("- z: 撤销上一个点")
        print("- b: 返回上一张")
        print("- d: 删除当前已保存 mask")
        print("- a: 删除当前已保存 mask 并返回上一张")
        print("- c: 清空当前点")
        print("- h: 显示/隐藏帮助面板")
        print("- m: 显示/隐藏遮罩")
        print("- r: 重置缩放和平移")
        print("- s: 保存当前 mask 并进入下一张")
        print("- n: 跳过当前图片")
        print("- q: 退出")
        print("- 自动保存进度，下次启动会继续")

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        # Windows 上 WINDOW_NORMAL 常把初始窗口缩得很小；强制与画布逻辑尺寸一致
        try:
            cv2.resizeWindow(WINDOW_NAME, int(self.display_width), int(self.display_height))
        except cv2.error:
            pass
        cv2.setMouseCallback(WINDOW_NAME, self._mouse_callback)

        index = self._load_progress(image_paths)
        while 0 <= index < len(image_paths):
            image_path = image_paths[index]
            self.current_index = index + 1
            mask_path = self.mask_dir / f"{image_path.stem}.png"
            self._save_progress(image_path)
            self._load_image(image_path, mask_path)
            action = self._label_single_image(image_path, mask_path)
            if action == "quit":
                break
            if action == "prev":
                index = max(index - 1, 0)
                continue
            index += 1

        cv2.destroyAllWindows()
        if index >= len(image_paths):
            self._clear_progress()
        print(f"处理完成，mask 保存在: {self.mask_dir}")

    def _load_image(self, image_path, mask_path):
        self.points = []
        self.labels = []
        self.cached_neg_signature = tuple()
        self.cached_pos_signature = tuple()
        self.cached_local_masks = {}
        self.cached_merged_mask_infer = None
        self.loaded_mask = None
        self.current_mask = None

        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"无法读取图片: {image_path}")
        self.current_image = image
        self.current_infer_image, self.infer_scale_x, self.infer_scale_y = self._build_infer_image(image)
        self.current_image_path = image_path

        self.fit_scale = self._get_fit_scale()
        self.min_scale = self.fit_scale
        self.scale = self.fit_scale
        self.viewport_x = 0
        self.viewport_y = 0
        self.cursor_x = None
        self.cursor_y = None

        if mask_path.exists():
            existing_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if existing_mask is not None:
                self.loaded_mask = (existing_mask > 127).astype(np.uint8)
                self.current_mask = self.loaded_mask.copy()

        self._refresh_preview()

        self._ensure_predictor()
        self.predictor.reset_image()
        self.predictor.set_image(self.current_infer_image)

    def _label_single_image(self, image_path, mask_path):
        while True:
            if self._window_closed():
                return "quit"
            title = (
                f"{WINDOW_NAME} | [{self.current_index}/{self.total_images}] {image_path.name} | "
                f"points={len(self.points)} | save:s skip:n back:b undo:z del:d del+back:a "
                f"zoom:+/- help:h quit:q"
            )
            try:
                cv2.setWindowTitle(WINDOW_NAME, title)
                cv2.imshow(WINDOW_NAME, self.current_display)
            except cv2.error:
                return "quit"
            key = cv2.waitKeyEx(20)

            if key == ord("q"):
                return "quit"
            if key in (ord("b"), 2424832):
                print(f"返回上一张: {image_path.name}")
                return "prev"
            if key == ord("a"):
                self._delete_saved_mask(mask_path)
                print(f"删除并返回上一张: {image_path.name}")
                return "prev"
            if key in (ord("n"), 2555904):
                print(f"跳过: {image_path.name}")
                return "next"
            if key == ord("d"):
                self._delete_saved_mask(mask_path)
                continue
            if key == ord("h"):
                self.show_help = not self.show_help
                self._refresh_preview()
                continue
            if key in (ord("+"), ord("=")):
                self._zoom(1.1)
                continue
            if key in (ord("-"), ord("_")):
                self._zoom(0.9)
                continue
            if key == ord("m"):
                self.show_mask = not self.show_mask
                self._refresh_preview()
                continue
            if key == ord("r"):
                self._reset_view()
                continue
            if key == ord("z"):
                self._undo_last_point()
                continue
            if key == ord("c"):
                self.points = []
                self.labels = []
                self.current_mask = self.loaded_mask.copy() if self.loaded_mask is not None else None
                self._refresh_preview()
                continue
            if key == ord("s"):
                if self.current_mask is None:
                    print("当前还没有可保存的 mask，请先点选目标")
                    continue
                already_exists = mask_path.exists()
                cv2.imwrite(str(mask_path), (self.current_mask * 255).astype(np.uint8))
                self._save_preview(mask_path)
                if not already_exists:
                    self.saved_mask_count += 1
                self.loaded_mask = self.current_mask.copy()
                print(f"已保存: {mask_path}")
                return "next"

    def _mouse_callback(self, event, x, y, flags, param):
        self.cursor_x = x
        self.cursor_y = y
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN) and self._is_click_in_overlay(x, y):
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self._add_point(x, y, label=1)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self._add_point(x, y, label=0)
        elif event == cv2.EVENT_MBUTTONDOWN:
            self.is_panning = True
            self.pan_anchor = (x, y)
            self.pan_origin = (self.viewport_x, self.viewport_y)
        elif event == cv2.EVENT_MBUTTONUP:
            self.is_panning = False
        elif event == cv2.EVENT_MOUSEMOVE and self.is_panning:
            dx = x - self.pan_anchor[0]
            dy = y - self.pan_anchor[1]
            self.viewport_x = self.pan_origin[0] - dx
            self.viewport_y = self.pan_origin[1] - dy
            self._refresh_preview()
        elif event == cv2.EVENT_MOUSEWHEEL:
            factor = 1.1 if flags > 0 else 0.9
            self._zoom(factor, anchor_x=x, anchor_y=y)

    def _add_point(self, x, y, label):
        coords = self._display_to_image_coords(x, y)
        if coords is None:
            return
        orig_x, orig_y = coords
        nearby_idx = self._find_nearby_point(orig_x, orig_y)
        if nearby_idx is not None:
            if self.labels[nearby_idx] == label:
                self.points.pop(nearby_idx)
                self.labels.pop(nearby_idx)
            else:
                self.points[nearby_idx] = [orig_x, orig_y]
                self.labels[nearby_idx] = label
        else:
            self.points.append([orig_x, orig_y])
            self.labels.append(label)
        self._predict_mask()
        self._refresh_preview()

    def _find_nearby_point(self, x, y):
        radius_sq = POINT_TOGGLE_RADIUS * POINT_TOGGLE_RADIUS
        for idx in range(len(self.points) - 1, -1, -1):
            px, py = self.points[idx]
            if (px - x) * (px - x) + (py - y) * (py - y) <= radius_sq:
                return idx
        return None

    def _undo_last_point(self):
        if not self.points:
            print("当前没有可撤销的点")
            return

        self.points.pop()
        self.labels.pop()
        self._predict_mask()
        self._refresh_preview()

    def _predict_mask(self):
        if not self.points:
            self.current_mask = self.loaded_mask.copy() if self.loaded_mask is not None else None
            return

        self._ensure_predictor()
        positive_points = [pt for pt, lb in zip(self.points, self.labels) if lb == 1]
        negative_points = [pt for pt, lb in zip(self.points, self.labels) if lb == 0]

        if not positive_points:
            self.current_mask = self.loaded_mask.copy() if self.loaded_mask is not None else None
            return

        current_neg_signature = tuple(tuple(pt) for pt in negative_points)
        current_pos_signature = tuple(tuple(pt) for pt in positive_points)

        # 负样本签名发生变化时，尝试走“增量负点”快路径；否则才整体作废缓存。
        # 关键思路：一个负点只会影响“当前局部 mask 已覆盖该点”的那些正样本；
        # 对局部 mask 根本没覆盖到该负点的正样本，SAM 的输出几乎不会变，
        # 因此可以安全复用其缓存，既大幅减少推理次数，又不影响标注质量。
        if current_neg_signature != self.cached_neg_signature:
            if not self._try_incremental_neg_update(
                current_neg_signature, negative_points
            ):
                self.cached_local_masks = {}
                self.cached_merged_mask_infer = None
                self.cached_pos_signature = tuple()
            self.cached_neg_signature = current_neg_signature

        active_positive_keys = set(current_pos_signature)
        stale_keys = [k for k in self.cached_local_masks.keys() if k not in active_positive_keys]
        for key in stale_keys:
            self.cached_local_masks.pop(key, None)
        if stale_keys:
            self.cached_merged_mask_infer = None

        incremental_add_only = (
            self.cached_merged_mask_infer is not None
            and len(current_pos_signature) == len(self.cached_pos_signature) + 1
            and current_pos_signature[:-1] == self.cached_pos_signature
        )

        if incremental_add_only:
            pos_key = current_pos_signature[-1]
            local_mask_infer = self.cached_local_masks.get(pos_key)
            if local_mask_infer is None:
                local_points = [list(pos_key), *negative_points]
                local_labels = [1] + [0] * len(negative_points)
                infer_points = self._points_to_infer_coords(local_points)
                pred_masks, pred_bboxes = self.predictor.inference_features(
                    features=self.predictor.features,
                    src_shape=self.current_infer_image.shape[:2],
                    points=np.asarray(infer_points, dtype=np.float32),
                    labels=np.asarray(local_labels, dtype=np.int32),
                    multimask_output=True,
                )
                local_mask_infer = self._extract_best_mask_from_prediction(pred_masks, pred_bboxes, infer_points, local_labels)
                if local_mask_infer is None:
                    self.current_mask = self.loaded_mask.copy() if self.loaded_mask is not None else None
                    return
                self.cached_local_masks[pos_key] = local_mask_infer
            merged_mask_infer = np.maximum(
                self.cached_merged_mask_infer.astype(np.uint8),
                local_mask_infer.astype(np.uint8),
            )
        else:
            merged_mask_infer = None
            for pos_pt in positive_points:
                pos_key = tuple(pos_pt)
                local_mask_infer = self.cached_local_masks.get(pos_key)
                if local_mask_infer is None:
                    local_points = [pos_pt, *negative_points]
                    local_labels = [1] + [0] * len(negative_points)
                    infer_points = self._points_to_infer_coords(local_points)
                    pred_masks, pred_bboxes = self.predictor.inference_features(
                        features=self.predictor.features,
                        src_shape=self.current_infer_image.shape[:2],
                        points=np.asarray(infer_points, dtype=np.float32),
                        labels=np.asarray(local_labels, dtype=np.int32),
                        multimask_output=True,
                    )
                    local_mask_infer = self._extract_best_mask_from_prediction(pred_masks, pred_bboxes, infer_points, local_labels)
                    if local_mask_infer is None:
                        continue
                    self.cached_local_masks[pos_key] = local_mask_infer
                if merged_mask_infer is None:
                    merged_mask_infer = local_mask_infer.astype(np.uint8)
                else:
                    merged_mask_infer = np.maximum(merged_mask_infer, local_mask_infer.astype(np.uint8))

        if merged_mask_infer is None:
            self.current_mask = self.loaded_mask.copy() if self.loaded_mask is not None else None
            return

        self.cached_merged_mask_infer = merged_mask_infer.astype(np.uint8)
        self.cached_pos_signature = current_pos_signature
        merged_mask = self._restore_mask_to_original(merged_mask_infer)
        if self.loaded_mask is not None:
            self.current_mask = np.maximum(merged_mask, self.loaded_mask).astype(np.uint8)
        else:
            self.current_mask = merged_mask.astype(np.uint8)

    def _try_incremental_neg_update(self, new_neg_signature, negative_points):
        """尝试在不作废全部缓存的前提下，处理负样本点的增量变化。

        仅支持“尾部追加一个负点”或“撤销最后一个负点”这两种常见情形；
        其它改动（中间删除、修改）仍走完整重算路径。对每个受影响的局部
        mask 重新推理，未被影响的缓存按原样保留；返回 True 表示增量
        更新成功（调用方无需清空缓存）。
        """
        if self.cached_merged_mask_infer is None or not self.cached_local_masks:
            return False

        old_sig = self.cached_neg_signature
        new_sig = new_neg_signature

        # 情形 A：尾部追加一个负点
        if len(new_sig) == len(old_sig) + 1 and new_sig[:-1] == old_sig:
            changed_neg = new_sig[-1]
        # 情形 B：撤销/删除最后一个负点
        elif len(new_sig) == len(old_sig) - 1 and old_sig[:-1] == new_sig:
            changed_neg = old_sig[-1]
        else:
            return False

        infer_h, infer_w = self.current_infer_image.shape[:2]
        nix, niy = self._points_to_infer_coords([list(changed_neg)])[0]
        nix = max(0, min(int(nix), infer_w - 1))
        niy = max(0, min(int(niy), infer_h - 1))

        # 只对“局部 mask 覆盖到该负点”的正样本重算；其余直接复用缓存。
        affected_keys = [
            k for k, m in self.cached_local_masks.items() if m[niy, nix] > 0
        ]
        for pos_key in affected_keys:
            local_points = [list(pos_key), *negative_points]
            local_labels = [1] + [0] * len(negative_points)
            infer_points = self._points_to_infer_coords(local_points)
            pred_masks, pred_bboxes = self.predictor.inference_features(
                features=self.predictor.features,
                src_shape=self.current_infer_image.shape[:2],
                points=np.asarray(infer_points, dtype=np.float32),
                labels=np.asarray(local_labels, dtype=np.int32),
                multimask_output=True,
            )
            new_local = self._extract_best_mask_from_prediction(
                pred_masks, pred_bboxes, infer_points, local_labels
            )
            if new_local is None:
                self.cached_local_masks.pop(pos_key, None)
            else:
                self.cached_local_masks[pos_key] = new_local

        # 重建合并 mask（仅在有正样本局部 mask 发生改动时才需要重建）
        if affected_keys:
            merged = None
            for m in self.cached_local_masks.values():
                merged = m.astype(np.uint8) if merged is None else np.maximum(merged, m.astype(np.uint8))
            self.cached_merged_mask_infer = merged
        return True

    def _extract_best_mask_from_prediction(self, pred_masks, pred_bboxes, points, labels):
        if pred_masks is None:
            return None
        if hasattr(pred_masks, "detach"):
            mask_data = pred_masks.detach().cpu().numpy()
        else:
            mask_data = np.asarray(pred_masks)
        if mask_data is None or len(mask_data) == 0:
            return None

        base_scores = None
        if pred_bboxes is not None and len(pred_bboxes) == len(mask_data):
            if hasattr(pred_bboxes, "detach"):
                pred_bboxes = pred_bboxes.detach().cpu().numpy()
            base_scores = pred_bboxes[:, 4].astype(np.float32)

        if base_scores is None:
            base_scores = np.zeros(len(mask_data), dtype=np.float32)

        prompt_scores = np.zeros(len(mask_data), dtype=np.float32)
        for idx, mask in enumerate(mask_data):
            pos_hits = 0.0
            neg_hits = 0.0
            for (px, py), label in zip(points, labels):
                inside = mask[int(py), int(px)] > 0.5
                if label == 1:
                    pos_hits += 2.0 if inside else -3.0
                else:
                    neg_hits += 3.0 if not inside else -8.0
            prompt_scores[idx] = pos_hits + neg_hits

        areas = mask_data.reshape(mask_data.shape[0], -1).sum(axis=1).astype(np.float32)
        area_penalty = areas / max(float(mask_data.shape[1] * mask_data.shape[2]), 1.0)
        final_scores = prompt_scores * 100.0 + base_scores * 10.0 - area_penalty
        best_idx = int(np.argmax(final_scores))
        return (mask_data[best_idx] > 0.5).astype(np.uint8)

    def _build_infer_image(self, image):
        if self.memory_level <= 1.0:
            return image, 1.0, 1.0
        h, w = image.shape[:2]
        infer_w = max(128, int(round(w / self.memory_level)))
        infer_h = max(128, int(round(h / self.memory_level)))
        if infer_w == w and infer_h == h:
            return image, 1.0, 1.0
        infer_image = cv2.resize(image, (infer_w, infer_h), interpolation=cv2.INTER_AREA)
        scale_x = infer_w / float(w)
        scale_y = infer_h / float(h)
        return infer_image, scale_x, scale_y

    def _points_to_infer_coords(self, points):
        if self.infer_scale_x == 1.0 and self.infer_scale_y == 1.0:
            return points
        h, w = self.current_infer_image.shape[:2]
        mapped = []
        for x, y in points:
            ix = int(round(x * self.infer_scale_x))
            iy = int(round(y * self.infer_scale_y))
            ix = max(0, min(ix, w - 1))
            iy = max(0, min(iy, h - 1))
            mapped.append([ix, iy])
        return mapped

    def _restore_mask_to_original(self, mask):
        if self.current_image is None:
            return mask.astype(np.uint8)
        target_h, target_w = self.current_image.shape[:2]
        if mask.shape[0] == target_h and mask.shape[1] == target_w:
            return mask.astype(np.uint8)
        restored = cv2.resize(mask.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        return (restored > 0).astype(np.uint8)

    def _ensure_predictor(self):
        if self.predictor is not None:
            return
        args = {**self.model.overrides, "conf": 0.25, "batch": 1, "mode": "predict", "rect": True}
        self.predictor = self.model._smart_load("predictor")(overrides=args, _callbacks=self.model.callbacks)
        self.predictor.setup_model(model=self.model.model, verbose=False)

    def _delete_saved_mask(self, mask_path):
        self.points = []
        self.labels = []
        self.cached_neg_signature = tuple()
        self.cached_pos_signature = tuple()
        self.cached_local_masks = {}
        self.cached_merged_mask_infer = None
        self.loaded_mask = None
        self.current_mask = None
        if mask_path.exists():
            mask_path.unlink()
            self.saved_mask_count = max(0, self.saved_mask_count - 1)
            print(f"已删除 mask: {mask_path}")
        else:
            print("当前图片还没有已保存的 mask")
        self._refresh_preview()

    def _handle_zoom(self, flags):
        factor = 1.1 if flags > 0 else 0.9
        self._zoom(factor)

    def _zoom(self, factor, anchor_x=None, anchor_y=None):
        old_scale = self.scale
        new_scale = min(max(old_scale * factor, self.min_scale), self.max_scale)
        if abs(new_scale - old_scale) < 1e-6:
            return
        if anchor_x is None:
            anchor_x = self.render_offset_x + self.render_crop_w // 2 if self.current_display is not None else self.display_width // 2
        if anchor_y is None:
            anchor_y = self.render_offset_y + self.render_crop_h // 2 if self.current_display is not None else self.display_height // 2

        anchor_rel_x, anchor_rel_y = self._display_to_canvas_coords(anchor_x, anchor_y)
        image_x = (anchor_rel_x + self.viewport_x) / old_scale
        image_y = (anchor_rel_y + self.viewport_y) / old_scale

        self.scale = new_scale
        self.viewport_x = int(round(image_x * new_scale - anchor_rel_x))
        self.viewport_y = int(round(image_y * new_scale - anchor_rel_y))
        self._refresh_preview()

    def _reset_view(self):
        self.viewport_x = 0
        self.viewport_y = 0
        self.fit_scale = self._get_fit_scale()
        self.min_scale = self.fit_scale
        self.scale = self.fit_scale
        self._refresh_preview()

    def _get_fit_scale(self):
        h, w = self.current_image.shape[:2]
        available_w = max(1, self.display_width)
        available_h = max(1, self.display_height - STATUS_BAR_HEIGHT - 8)
        return min(1.0, available_w / float(w), available_h / float(h))

    def _get_resized_image(self):
        h, w = self.current_image.shape[:2]
        display_h = max(1, int(round(h * self.scale)))
        display_w = max(1, int(round(w * self.scale)))
        return cv2.resize(self.current_image, (display_w, display_h))

    def _clamp_viewport(self, full_w, full_h):
        max_x = max(0, full_w - self.display_width)
        max_y = max(0, full_h - self.display_height)
        self.viewport_x = max(0, min(self.viewport_x, max_x))
        self.viewport_y = max(0, min(self.viewport_y, max_y))

    def _crop_to_viewport(self, canvas):
        full_h, full_w = canvas.shape[:2]
        self._clamp_viewport(full_w, full_h)

        crop_w = min(self.display_width, full_w)
        crop_h = min(self.display_height, full_h)

        x0 = self.viewport_x
        y0 = self.viewport_y
        x1 = x0 + crop_w
        y1 = y0 + crop_h
        cropped = canvas[y0:y1, x0:x1].copy()
        viewport = np.zeros((self.display_height, self.display_width, 3), dtype=canvas.dtype)
        offset_x = max(0, (self.display_width - cropped.shape[1]) // 2)
        offset_y = max(0, (self.display_height - cropped.shape[0]) // 2)
        viewport[offset_y:offset_y + cropped.shape[0], offset_x:offset_x + cropped.shape[1]] = cropped
        self.render_offset_x = offset_x
        self.render_offset_y = offset_y
        self.render_crop_w = cropped.shape[1]
        self.render_crop_h = cropped.shape[0]
        return viewport

    def _display_to_canvas_coords(self, x, y):
        if self.render_crop_w <= 0 or self.render_crop_h <= 0:
            return 0, 0
        rel_x = x - self.render_offset_x
        rel_y = y - self.render_offset_y
        rel_x = max(0, min(rel_x, self.render_crop_w - 1))
        rel_y = max(0, min(rel_y, self.render_crop_h - 1))
        return rel_x, rel_y

    def _display_to_image_coords(self, x, y):
        if (
            x < self.render_offset_x
            or y < self.render_offset_y
            or x >= self.render_offset_x + self.render_crop_w
            or y >= self.render_offset_y + self.render_crop_h
        ):
            return None
        rel_x, rel_y = self._display_to_canvas_coords(x, y)
        h, w = self.current_image.shape[:2]
        orig_x = int(round((rel_x + self.viewport_x) / self.scale))
        orig_y = int(round((rel_y + self.viewport_y) / self.scale))
        orig_x = max(0, min(orig_x, w - 1))
        orig_y = max(0, min(orig_y, h - 1))
        return orig_x, orig_y

    def _get_help_panel_geometry(self, canvas):
        canvas_h, canvas_w = canvas.shape[:2]
        font_scale = max(0.38, min(0.58, canvas_w / 1800.0, canvas_h / 1100.0))
        line_height = max(18, int(round(24 * font_scale / 0.6)))
        panel_width = max(220, min(int(canvas_w * 0.42), canvas_w - 20))
        panel_height = line_height * len(HELP_LINES) + 20
        return font_scale, line_height, panel_width, panel_height

    def _draw_help_panel(self, canvas):
        font_scale, line_height, panel_width, panel_height = self._get_help_panel_geometry(canvas)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (10, 10), (10 + panel_width, 10 + panel_height), (25, 25, 25), -1)
        canvas = cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0)
        for idx, line in enumerate(HELP_LINES):
            y = 30 + idx * line_height
            cv2.putText(
                canvas,
                line,
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return canvas

    def _is_click_in_overlay(self, x, y):
        if self.current_display is None:
            return False
        canvas_h, canvas_w = self.current_display.shape[:2]
        if y >= max(canvas_h - STATUS_BAR_HEIGHT, 0):
            return True
        if self.show_help:
            _, _, panel_width, panel_height = self._get_help_panel_geometry(self.current_display)
            if 10 <= x <= 10 + panel_width and 10 <= y <= 10 + panel_height:
                return True
        return False

    def _window_closed(self):
        try:
            return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def _refresh_preview(self):
        canvas = self._get_resized_image()

        if self.show_mask and self.current_mask is not None:
            mask_vis = cv2.resize(
                self.current_mask,
                (canvas.shape[1], canvas.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            overlay = np.zeros_like(canvas)
            overlay[:, :, 1] = 255
            alpha = 0.35
            canvas = np.where(mask_vis[..., None] > 0, (1 - alpha) * canvas + alpha * overlay, canvas)
            canvas = canvas.astype(np.uint8)

        for (px, py), label in zip(self.points, self.labels):
            color = (0, 255, 0) if label == 1 else (0, 0, 255)
            cv2.circle(canvas, (int(round(px * self.scale)), int(round(py * self.scale))), 5, color, -1)
            cv2.circle(canvas, (int(round(px * self.scale)), int(round(py * self.scale))), 9, color, 2)

        canvas = self._crop_to_viewport(canvas)

        if self.show_help:
            canvas = self._draw_help_panel(canvas)

        overlay = canvas.copy()
        cv2.rectangle(
            overlay,
            (0, canvas.shape[0] - STATUS_BAR_HEIGHT),
            (canvas.shape[1], canvas.shape[0]),
            (20, 20, 20),
            -1,
        )
        canvas = cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0)

        cv2.putText(
            canvas,
            (
                f"zoom: {self.scale:.2f} | viewport: ({self.viewport_x}, {self.viewport_y}) | "
                f"mask: {'on' if self.show_mask else 'off'}"
            ),
            (10, max(canvas.shape[0] - 12, STATUS_BAR_HEIGHT // 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            (
                f"image {self.current_index}/{self.total_images} | "
                f"saved masks: {self._count_saved_masks()} | "
                f"remaining: {self.total_images - self.current_index}"
            ),
            (10, max(canvas.shape[0] - 34, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )

        self.current_display = canvas

    def _save_preview(self, mask_path):
        preview = self.current_image.copy()
        if self.current_mask is not None:
            overlay = np.zeros_like(preview)
            overlay[:, :, 1] = 255
            alpha = 0.35
            preview = np.where(self.current_mask[..., None] > 0, (1 - alpha) * preview + alpha * overlay, preview)
            preview = preview.astype(np.uint8)

        preview_path = self.preview_dir / f"{mask_path.stem}_overlay.png"
        cv2.imwrite(str(preview_path), preview)

    def _load_progress(self, image_paths):
        if self.restart:
            self._clear_progress()
            return 0
        if not self.progress_path.exists():
            return 0
        try:
            data = json.loads(self.progress_path.read_text(encoding="utf-8"))
        except Exception:
            return 0

        last_name = data.get("last_image_name")
        if not last_name:
            return 0
        for idx, path in enumerate(image_paths):
            if path.name == last_name:
                print(f"检测到上次进度，从 {path.name} 继续")
                return idx
        return 0

    def _save_progress(self, image_path):
        payload = {"last_image_name": image_path.name}
        self.progress_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _clear_progress(self):
        if self.progress_path.exists():
            self.progress_path.unlink()

    def _count_saved_masks(self):
        return self.saved_mask_count


def resolve_dirs(data_root=None, image_dir=None, mask_dir=None):
    if data_root:
        root = Path(data_root)
        resolved_image_dir = root / "image"
        resolved_mask_dir = root / "mask"
    elif image_dir:
        resolved_image_dir = Path(image_dir)
        if mask_dir:
            resolved_mask_dir = Path(mask_dir)
        else:
            resolved_mask_dir = resolved_image_dir.parent / "mask"
    else:
        raise ValueError("必须提供 --data_root 或 --image_dir")

    return resolved_image_dir, resolved_mask_dir


def main():
    parser = argparse.ArgumentParser(description="逐张点击选择分割对象，并保存 mask 到 mask 文件夹")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_SAM3_WEIGHTS),
        help="SAM3 / SAM 权重路径（本地不存在时会尝试自动下载）",
    )
    parser.add_argument("--data_root", default=None, help="数据根目录，要求包含 image/ 和 mask/")
    parser.add_argument("--image_dir", default=None, help="图片目录，若不传 mask_dir，则默认保存到同级 mask/")
    parser.add_argument("--mask_dir", default=None, help="mask 保存目录")
    parser.add_argument("--display_width", type=int, default=1600, help="显示窗口宽度（画布逻辑尺寸，亦会 resizeWindow）")
    parser.add_argument("--display_height", type=int, default=1000, help="显示窗口高度")
    parser.add_argument("--L", type=float, default=1.0, help="显存轻量级别，>1 会按比例降采样后做 SAM 推理（推荐 1.3~2.0）")
    parser.add_argument("--overwrite", action="store_true", help="是否覆盖已存在 mask")
    parser.add_argument("--restart", action="store_true", help="忽略上次进度，从头开始")
    args = parser.parse_args()

    image_dir, mask_dir = resolve_dirs(args.data_root, args.image_dir, args.mask_dir)
    if not image_dir.exists():
        raise RuntimeError(f"图片目录不存在: {image_dir}")

    labeler = InteractiveMaskLabeler(
        model_path=args.model,
        image_dir=image_dir,
        mask_dir=mask_dir,
        display_width=args.display_width,
        display_height=args.display_height,
        memory_level=args.L,
        skip_existing=not args.overwrite,
        restart=args.restart,
    )
    labeler.run()


if __name__ == "__main__":
    main()
