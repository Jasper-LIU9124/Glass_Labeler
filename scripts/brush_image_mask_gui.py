# useful for glass semantic segmentation -- Jasper_LIU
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


WINDOW_NAME = "Brush Mask Labeler"
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

HELP_LINES = [
    "Left drag: paint (auto-fill loop)",
    "Eraser + drag: erase / lasso",
    "v: POLYGON mode (click vertices)",
    "  Enter / Rclick: commit polygon",
    "  Esc: cancel / exit polygon mode",
    "  z: drop last vertex (in polygon)",
    "t: RECT mode (2-click rectangle)",
    "  Lclick #1/#2: opposite corners",
    "  Esc: cancel / exit rect mode",
    "Right click: delete whole region",
    "[ / ]: brush size - / +",
    "e: toggle eraser",
    "g: SAM3 'glass' pre-label",
    "f: flood-fill at cursor",
    "z: undo  | y: redo",
    "c: clear current mask",
    "x: reset to saved mask",
    "0: fill ALL BLACK (no target)",
    "1: fill ALL WHITE (full target)",
    "Middle drag: pan  | Wheel: zoom",
    "+/-: zoom          r: reset view",
    "Left/Right arrow: prev / next",
    "b: prev  a: del+prev  d: del saved",
    "m: toggle overlay  h: toggle help",
    "s: save & next  n: skip  q: quit",
]

STATUS_BAR_HEIGHT = 52
DEFAULT_BRUSH_SIZE = 6
MIN_BRUSH_SIZE = 1
MAX_BRUSH_SIZE = 200
MAX_UNDO = 30
SAM3_FALLBACK_URLS = [
    "https://huggingface.co/1038lab/sam3/resolve/main/sam3.pt",
    "https://huggingface.co/1038lab/sam3/resolve/main/sam3.pt?download=true",
]
# 相对本仓库 `weights/sam3.pt`；可通过 CLI 覆盖
DEFAULT_SAM3_WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "sam3.pt"


def ensure_sam3_model(model_path):
    """尝试定位/下载 sam3.pt，用于可选的语义预标注。找不到时返回 None。"""
    if not model_path:
        return None
    model_path = Path(model_path).expanduser()
    if model_path.exists():
        return model_path

    try:
        from ultralytics.utils.downloads import attempt_download_asset, safe_download
    except Exception:
        return None

    print(f"未找到本地 SAM3 权重: {model_path}，尝试自动下载…")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        downloaded = attempt_download_asset(file=model_path.name, repo="ultralytics/assets")
        downloaded = Path(downloaded).expanduser()
        if downloaded.exists():
            return downloaded
    except Exception as exc:
        print(f"ultralytics assets 下载失败: {exc}")

    if model_path.name == "sam3.pt":
        for url in SAM3_FALLBACK_URLS:
            try:
                print(f"尝试直链下载: {url}")
                safe_download(url=url, file=str(model_path), min_bytes=1e6, retry=2)
                if model_path.exists():
                    return model_path
            except Exception as exc:
                print(f"下载失败: {exc}")
    return None


class BrushMaskLabeler:
    def __init__(
        self,
        image_dir,
        mask_dir,
        display_width=1600,
        display_height=1000,
        skip_existing=True,
        restart=False,
        sam3_model_path=None,
        sam3_text="glass",
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.preview_dir = self.mask_dir.parent / "mask_preview"
        self.progress_path = self.mask_dir.parent / ".brush_labeler_progress.json"
        self.display_width = display_width
        self.display_height = display_height
        self.skip_existing = skip_existing
        self.restart = restart
        self.mask_dir.mkdir(parents=True, exist_ok=True)
        self.preview_dir.mkdir(parents=True, exist_ok=True)

        # SAM3 相关（按需懒加载）
        self.sam3_model_path = sam3_model_path
        self.sam3_text = sam3_text
        self._sam_model = None
        self._sam_failed = False

        # 画布与图像
        self.current_image = None
        self.current_display = None
        self.current_image_path = None
        self.current_mask = None          # uint8 {0,1}，持有当前正在编辑的 mask
        self.loaded_mask = None           # uint8 {0,1}，来自磁盘的已保存 mask（用于 x 重置）
        self.active_stroke = None         # uint8 {0,1}，当前笔触临时图层
        self.stroke_points = []           # [(x,y), ...] 图像坐标
        self.stroke_brush_size = DEFAULT_BRUSH_SIZE

        # 工具状态
        self.brush_size = DEFAULT_BRUSH_SIZE
        self.eraser_mode = False
        self.is_drawing = False
        self.polygon_mode = False         # 多点多边形模式
        self.polygon_points = []          # 已落下的顶点 [(x,y), ...] 图像坐标
        self.rect_mode = False            # 两点矩形模式
        self.rect_points = []             # 0/1 个点，第二个点落下即提交

        # 撤销/重做
        self.undo_stack = []
        self.redo_stack = []

        # 视图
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

        # 统计
        self.current_index = 0
        self.total_images = 0
        self.saved_mask_count = 0
        self.all_image_paths = []

        # 渲染
        self.render_offset_x = 0
        self.render_offset_y = 0
        self.render_crop_w = 0
        self.render_crop_h = 0

        # 渲染缓存：避免每帧都对整张大图 resize 与 mask 全图合成
        self._mask_version = 0            # current_mask 改动时递增
        self._cached_resized_image = None
        self._cached_resized_scale = None
        self._cached_overlay_canvas = None  # resized image + committed mask overlay
        self._cached_overlay_key = None     # (scale, mask_version, show_mask)
        self._last_cursor_pos = (-1, -1)
        self._display_dirty = True          # 延迟渲染标记，主循环一帧一次

    # -------------------------------------------------------------- 主循环 --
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

        print(f"共找到 {len(image_paths)} 张待标注图片")
        print("操作说明：")
        for line in HELP_LINES:
            print(f"- {line}")

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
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

    # ------------------------------------------------------------ 图像加载 --
    def _load_image(self, image_path, mask_path):
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"无法读取图片: {image_path}")
        self.current_image = image
        self.current_image_path = image_path

        h, w = image.shape[:2]
        self.loaded_mask = None
        if mask_path.exists():
            existing_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if existing_mask is not None:
                if existing_mask.shape[:2] != (h, w):
                    existing_mask = cv2.resize(
                        existing_mask, (w, h), interpolation=cv2.INTER_NEAREST
                    )
                self.loaded_mask = (existing_mask > 127).astype(np.uint8)

        self.current_mask = (
            self.loaded_mask.copy() if self.loaded_mask is not None
            else np.zeros((h, w), dtype=np.uint8)
        )
        self.active_stroke = None
        self.stroke_points = []
        self.is_drawing = False
        self.polygon_points = []
        self.rect_points = []
        self.undo_stack = []
        self.redo_stack = []

        self.fit_scale = self._get_fit_scale()
        self.min_scale = self.fit_scale
        self.scale = self.fit_scale
        self.viewport_x = 0
        self.viewport_y = 0
        self.cursor_x = None
        self.cursor_y = None

        self._mask_version += 1
        self._cached_resized_image = None
        self._cached_resized_scale = None
        self._cached_overlay_canvas = None
        self._cached_overlay_key = None
        self._display_dirty = True
        self._refresh_preview()  # 首帧同步渲染，保证 imshow 前有画面

    def _label_single_image(self, image_path, mask_path):
        while True:
            if self._window_closed():
                return "quit"
            tool = "eraser" if self.eraser_mode else "brush"
            if self.polygon_mode:
                tool = f"polygon({len(self.polygon_points)}pts)/" + tool
            elif self.rect_mode:
                tool = f"rect({len(self.rect_points)}pts)/" + tool
            title = (
                f"{WINDOW_NAME} | [{self.current_index}/{self.total_images}] {image_path.name}"
                f" | tool={tool} size={self.brush_size} | save:s skip:n back:b del:d quit:q"
            )
            if self._display_dirty:
                self._refresh_preview()
                self._display_dirty = False
            try:
                cv2.setWindowTitle(WINDOW_NAME, title)
                cv2.imshow(WINDOW_NAME, self.current_display)
            except cv2.error:
                return "quit"
            key = cv2.waitKeyEx(15)

            if key == -1:
                continue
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
                self._display_dirty = True
                continue
            if key in (ord("+"), ord("=")):
                self._zoom(1.1)
                continue
            if key in (ord("-"), ord("_")):
                self._zoom(0.9)
                continue
            if key == ord("m"):
                self.show_mask = not self.show_mask
                self._display_dirty = True
                continue
            if key == ord("r"):
                self._reset_view()
                continue
            if key == ord("e"):
                self.eraser_mode = not self.eraser_mode
                print(f"橡皮擦模式: {'ON' if self.eraser_mode else 'OFF'}")
                self._display_dirty = True
                continue
            if key == ord("v"):
                self.polygon_mode = not self.polygon_mode
                if not self.polygon_mode:
                    self.polygon_points = []
                if self.polygon_mode:
                    self.rect_mode = False
                    self.rect_points = []
                print(f"多边形模式: {'ON' if self.polygon_mode else 'OFF'}")
                self._display_dirty = True
                continue
            if key == ord("t"):
                self.rect_mode = not self.rect_mode
                if not self.rect_mode:
                    self.rect_points = []
                if self.rect_mode:
                    self.polygon_mode = False
                    self.polygon_points = []
                print(f"矩形模式: {'ON' if self.rect_mode else 'OFF'}")
                self._display_dirty = True
                continue
            if self.polygon_mode and key == 27:  # ESC
                if self.polygon_points:
                    self.polygon_points = []
                    print("已清空当前多边形点")
                else:
                    self.polygon_mode = False
                    print("多边形模式: OFF")
                self._display_dirty = True
                continue
            if self.rect_mode and key == 27:  # ESC
                if self.rect_points:
                    self.rect_points = []
                    print("已清空当前矩形点")
                else:
                    self.rect_mode = False
                    print("矩形模式: OFF")
                self._display_dirty = True
                continue
            if self.polygon_mode and key in (13, 32):  # Enter / Space 提交
                self._commit_polygon()
                continue
            if self.polygon_mode and self.polygon_points and key == ord("z"):
                # 多边形模式且有待落定顶点：z = 回退最近一个顶点
                self.polygon_points.pop()
                self._display_dirty = True
                continue
            if key == ord("["):
                self.brush_size = max(MIN_BRUSH_SIZE, self.brush_size - 2)
                self._display_dirty = True
                continue
            if key == ord("]"):
                self.brush_size = min(MAX_BRUSH_SIZE, self.brush_size + 2)
                self._display_dirty = True
                continue
            if key == ord("z"):
                self._undo()
                continue
            if key == ord("y"):
                self._redo()
                continue
            if key == ord("c"):
                self._push_undo()
                self.current_mask[:] = 0
                self._mask_version += 1
                self._display_dirty = True
                continue
            if key == ord("x"):
                self._push_undo()
                if self.loaded_mask is not None:
                    self.current_mask = self.loaded_mask.copy()
                else:
                    self.current_mask[:] = 0
                self._mask_version += 1
                self._display_dirty = True
                continue
            if key == ord("0"):
                self._push_undo()
                self.current_mask[:] = 0
                self._mask_version += 1
                print("已填充全黑掩膜（整张无目标）")
                self._display_dirty = True
                continue
            if key == ord("1"):
                self._push_undo()
                self.current_mask[:] = 1
                self._mask_version += 1
                print("已填充全白掩膜（整张均为目标）")
                self._display_dirty = True
                continue
            if key == ord("g"):
                self._run_sam3_prelabel()
                continue
            if key == ord("f"):
                if self.cursor_x is not None and self.cursor_y is not None:
                    coords = self._display_to_image_coords(self.cursor_x, self.cursor_y)
                    if coords is not None:
                        self._flood_fill_at(*coords)
                continue
            if key == ord("s"):
                if self.current_mask is None:
                    print("当前还没有可保存的 mask")
                    continue
                if self.polygon_mode and self.polygon_points:
                    self._commit_polygon()  # 保存前先把待落定的多边形吃掉
                if self.rect_mode and self.rect_points:
                    self.rect_points = []
                already_exists = mask_path.exists()
                cv2.imwrite(str(mask_path), (self.current_mask * 255).astype(np.uint8))
                self._save_preview(mask_path)
                if not already_exists:
                    self.saved_mask_count += 1
                self.loaded_mask = self.current_mask.copy()
                print(f"已保存: {mask_path}")
                return "next"

    # ------------------------------------------------------------ 鼠标逻辑 --
    def _mouse_callback(self, event, x, y, flags, param):
        self.cursor_x = x
        self.cursor_y = y

        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN) and self._is_click_in_overlay(x, y):
            return

        # 矩形模式：左键两点确定矩形（对角点）
        if self.rect_mode:
            if event == cv2.EVENT_LBUTTONDOWN:
                coords = self._display_to_image_coords(x, y)
                if coords is not None:
                    if not self.rect_points:
                        self.rect_points = [coords]
                    else:
                        self._commit_rectangle(self.rect_points[0], coords)
                self._display_dirty = True
                return
            if event == cv2.EVENT_RBUTTONDOWN:
                if self.rect_points:
                    self.rect_points = []
                    self._display_dirty = True
                return
            if event == cv2.EVENT_MOUSEMOVE:
                if self.is_panning:
                    dx = x - self.pan_anchor[0]
                    dy = y - self.pan_anchor[1]
                    self.viewport_x = self.pan_origin[0] - dx
                    self.viewport_y = self.pan_origin[1] - dy
                self._display_dirty = True
                return
            if event == cv2.EVENT_MBUTTONDOWN:
                self.is_panning = True
                self.pan_anchor = (x, y)
                self.pan_origin = (self.viewport_x, self.viewport_y)
                return
            if event == cv2.EVENT_MBUTTONUP:
                self.is_panning = False
                return
            if event == cv2.EVENT_MOUSEWHEEL:
                factor = 1.1 if flags > 0 else 0.9
                self._zoom(factor, anchor_x=x, anchor_y=y)
                return
            return

        # 多边形模式：左键加点，右键完成，不走拖拽笔触逻辑
        if self.polygon_mode:
            if event == cv2.EVENT_LBUTTONDOWN:
                coords = self._display_to_image_coords(x, y)
                if coords is not None:
                    self.polygon_points.append(coords)
                    self._display_dirty = True
                return
            if event == cv2.EVENT_RBUTTONDOWN:
                self._commit_polygon()
                return
            if event == cv2.EVENT_MOUSEMOVE:
                if self.is_panning:
                    dx = x - self.pan_anchor[0]
                    dy = y - self.pan_anchor[1]
                    self.viewport_x = self.pan_origin[0] - dx
                    self.viewport_y = self.pan_origin[1] - dy
                self._display_dirty = True
                return
            if event == cv2.EVENT_MBUTTONDOWN:
                self.is_panning = True
                self.pan_anchor = (x, y)
                self.pan_origin = (self.viewport_x, self.viewport_y)
                return
            if event == cv2.EVENT_MBUTTONUP:
                self.is_panning = False
                return
            if event == cv2.EVENT_MOUSEWHEEL:
                factor = 1.1 if flags > 0 else 0.9
                self._zoom(factor, anchor_x=x, anchor_y=y)
                return
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            coords = self._display_to_image_coords(x, y)
            if coords is None:
                return
            self._begin_stroke(coords)
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.is_drawing and (flags & cv2.EVENT_FLAG_LBUTTON):
                coords = self._display_to_image_coords(x, y)
                if coords is not None:
                    self._extend_stroke(coords)
            elif self.is_panning:
                dx = x - self.pan_anchor[0]
                dy = y - self.pan_anchor[1]
                self.viewport_x = self.pan_origin[0] - dx
                self.viewport_y = self.pan_origin[1] - dy
                self._display_dirty = True
            else:
                self._display_dirty = True
        elif event == cv2.EVENT_LBUTTONUP:
            if self.is_drawing:
                self._end_stroke()
        elif event == cv2.EVENT_RBUTTONDOWN:
            coords = self._display_to_image_coords(x, y)
            if coords is not None:
                self._delete_region_at(*coords)
        elif event == cv2.EVENT_MBUTTONDOWN:
            self.is_panning = True
            self.pan_anchor = (x, y)
            self.pan_origin = (self.viewport_x, self.viewport_y)
        elif event == cv2.EVENT_MBUTTONUP:
            self.is_panning = False
        elif event == cv2.EVENT_MOUSEWHEEL:
            factor = 1.1 if flags > 0 else 0.9
            self._zoom(factor, anchor_x=x, anchor_y=y)

    # ------------------------------------------------------------ 笔触逻辑 --
    def _begin_stroke(self, coords):
        if self.current_image is None:
            return
        self._push_undo()
        h, w = self.current_image.shape[:2]
        self.active_stroke = np.zeros((h, w), dtype=np.uint8)
        self.stroke_points = [coords]
        self.stroke_brush_size = self.brush_size
        self.is_drawing = True
        self._draw_dab(self.active_stroke, coords, 1)
        self._display_dirty = True

    def _extend_stroke(self, coords):
        if not self.is_drawing or self.active_stroke is None:
            return
        if self.stroke_points and self.stroke_points[-1] == coords:
            return
        prev = self.stroke_points[-1] if self.stroke_points else coords
        self._draw_line(self.active_stroke, prev, coords, 1)
        self.stroke_points.append(coords)
        self._display_dirty = True

    def _end_stroke(self):
        if not self.is_drawing or self.active_stroke is None:
            self.is_drawing = False
            return
        self.is_drawing = False

        # 画笔 / 橡皮 都走 "笔触 + 闭合内部填充"：
        # - 画笔：作为并集加到 mask 上
        # - 橡皮：作为圈选擦除，把填充区域在 mask 上清 0（画圈一次性清除圈内）
        filled = self._close_and_fill(self.active_stroke)
        if self.eraser_mode:
            self.current_mask = np.where(filled > 0, 0, self.current_mask).astype(np.uint8)
        else:
            self.current_mask = np.maximum(self.current_mask, filled).astype(np.uint8)

        self.active_stroke = None
        self.stroke_points = []
        self._mask_version += 1
        self._display_dirty = True

    # ------------------------------------------------------------ 多边形 --
    def _commit_polygon(self):
        """把 polygon_points 固化到 current_mask：
        - 1 点：画一个方形笔刷 dab
        - 2 点：按方形画笔画一条线段
        - >=3 点：按封闭多边形填充（再沿边走一遍方形描边，兜底薄多边形）
        eraser_mode 开启时等价区域从 mask 中擦除。
        """
        if self.current_image is None or not self.polygon_points:
            self.polygon_points = []
            return
        h, w = self.current_image.shape[:2]
        stroke = np.zeros((h, w), dtype=np.uint8)
        self.stroke_brush_size = self.brush_size

        pts = self.polygon_points
        if len(pts) == 1:
            self._draw_dab(stroke, pts[0], 1)
        elif len(pts) == 2:
            self._draw_line(stroke, pts[0], pts[1], 1)
        else:
            poly = np.array(pts, dtype=np.int32)
            cv2.fillPoly(stroke, [poly], 1)
            for i in range(len(pts)):
                self._draw_line(stroke, pts[i], pts[(i + 1) % len(pts)], 1)

        self._push_undo()
        if self.eraser_mode:
            self.current_mask = np.where(stroke > 0, 0, self.current_mask).astype(np.uint8)
        else:
            self.current_mask = np.maximum(self.current_mask, stroke).astype(np.uint8)
        self.polygon_points = []
        self._mask_version += 1
        self._display_dirty = True

    def _commit_rectangle(self, p0, p1):
        """用两点（对角点）提交矩形区域。"""
        if self.current_image is None:
            self.rect_points = []
            return
        h, w = self.current_image.shape[:2]
        stroke = np.zeros((h, w), dtype=np.uint8)
        x0, y0 = p0
        x1, y1 = p1
        xa, xb = sorted((x0, x1))
        ya, yb = sorted((y0, y1))
        cv2.rectangle(stroke, (xa, ya), (xb, yb), 1, -1, cv2.LINE_8)

        self._push_undo()
        if self.eraser_mode:
            self.current_mask = np.where(stroke > 0, 0, self.current_mask).astype(np.uint8)
        else:
            self.current_mask = np.maximum(self.current_mask, stroke).astype(np.uint8)
        self.rect_points = []
        self._mask_version += 1
        self._display_dirty = True

    def _draw_dab(self, canvas, coords, color):
        """方形 stamp（含单像素兜底）。"""
        cx, cy = coords
        size = max(1, int(self.stroke_brush_size))
        r = size // 2
        h, w = canvas.shape[:2]
        x0 = max(0, cx - r)
        y0 = max(0, cy - r)
        x1 = min(w, cx + (size - r))
        y1 = min(h, cy + (size - r))
        if x1 > x0 and y1 > y0:
            canvas[y0:y1, x0:x1] = int(color)

    def _draw_line(self, canvas, p0, p1, color):
        """沿两点之间等间距 stamp 方形，形成真正的方头线条。"""
        x0, y0 = p0
        x1, y1 = p1
        size = max(1, int(self.stroke_brush_size))
        dx = x1 - x0
        dy = y1 - y0
        dist = int(round((dx * dx + dy * dy) ** 0.5))
        step = max(1, size // 2)
        steps = max(1, dist // step)
        for i in range(steps + 1):
            t = i / steps
            cx = int(round(x0 + dx * t))
            cy = int(round(y0 + dy * t))
            self._draw_dab(canvas, (cx, cy), color)

    def _close_and_fill(self, stroke_mask):
        """把一笔画的线条视作边界：
        - 如起终点靠近，直接按多边形填充；
        - 否则做形态学闭运算桥接小缺口，然后从图像四角 flood fill 得到外部，
          把仍为 0 的像素视为闭合区域内部。
        - 若仍不闭合，则只返回笔触本身（即描边）。
        """
        result = stroke_mask.copy()
        if len(self.stroke_points) >= 3:
            pts = np.array(self.stroke_points, dtype=np.int32)
            start = pts[0]
            end = pts[-1]
            dist = float(np.linalg.norm(start - end))
            polygon_mode = dist <= max(self.stroke_brush_size * 3, 10) and len(pts) >= 6
            if polygon_mode:
                poly_fill = np.zeros_like(stroke_mask)
                cv2.fillPoly(poly_fill, [pts], 1)
                result = np.maximum(result, poly_fill).astype(np.uint8)
                return result

        # 形态学闭运算：桥接因手抖产生的小缺口
        k = max(3, self.stroke_brush_size // 2)
        if k % 2 == 0:
            k += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bridged = cv2.morphologyEx(stroke_mask, cv2.MORPH_CLOSE, kernel)

        h, w = bridged.shape
        flood = bridged.copy()
        ff = np.zeros((h + 2, w + 2), np.uint8)
        seeded = False
        for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
            if flood[sy, sx] == 0:
                cv2.floodFill(flood, ff, (sx, sy), 2)
                seeded = True
        if not seeded:
            # 所有角都在笔触上，直接返回描边
            return result

        interior = (flood == 0).astype(np.uint8)
        if interior.sum() == 0:
            # 没有被完全围起来的区域，仅保留描边
            return result
        result = np.maximum(result, interior).astype(np.uint8)
        result = np.maximum(result, bridged).astype(np.uint8)
        return result

    # ------------------------------------------------------------ 局部操作 --
    def _delete_region_at(self, x, y):
        """右键：抹掉点击处所在的整块连通 mask 区域。"""
        if self.current_mask is None:
            return
        h, w = self.current_mask.shape
        if not (0 <= x < w and 0 <= y < h):
            return
        if self.current_mask[y, x] == 0:
            print("点击位置不在任何 mask 上")
            return
        num, labels = cv2.connectedComponents(self.current_mask, connectivity=8)
        target = labels[y, x]
        if target == 0:
            return
        self._push_undo()
        self.current_mask = np.where(labels == target, 0, self.current_mask).astype(np.uint8)
        self._mask_version += 1
        self._display_dirty = True

    def _flood_fill_at(self, x, y):
        """f 键：在非 mask 区域点击时，补全到该位置所在的“被 mask 圈住的洞”。"""
        if self.current_mask is None:
            return
        h, w = self.current_mask.shape
        if not (0 <= x < w and 0 <= y < h):
            return
        if self.current_mask[y, x] != 0:
            return
        inv = (self.current_mask == 0).astype(np.uint8)
        num, labels = cv2.connectedComponents(inv, connectivity=4)
        target = labels[y, x]
        if target == 0:
            return
        # 若该连通区域触及边界，说明不是被围住的洞，拒绝填充
        touches_border = (
            np.any(labels[0, :] == target)
            or np.any(labels[-1, :] == target)
            or np.any(labels[:, 0] == target)
            or np.any(labels[:, -1] == target)
        )
        if touches_border:
            print("该位置不是被 mask 围住的封闭区域，无法 flood fill")
            return
        self._push_undo()
        self.current_mask = np.where(labels == target, 1, self.current_mask).astype(np.uint8)
        self._mask_version += 1
        self._display_dirty = True

    # -------------------------------------------------------------- 撤销 --
    def _push_undo(self):
        if self.current_mask is None:
            return
        self.undo_stack.append(self.current_mask.copy())
        if len(self.undo_stack) > MAX_UNDO:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def _undo(self):
        if not self.undo_stack:
            print("没有可撤销的操作")
            return
        self.redo_stack.append(self.current_mask.copy())
        self.current_mask = self.undo_stack.pop()
        self._mask_version += 1
        self._display_dirty = True

    def _redo(self):
        if not self.redo_stack:
            print("没有可重做的操作")
            return
        self.undo_stack.append(self.current_mask.copy())
        self.current_mask = self.redo_stack.pop()
        self._mask_version += 1
        self._display_dirty = True

    # ------------------------------------------------------- SAM3 预标注 --
    def _run_sam3_prelabel(self):
        if self._sam_failed:
            print("SAM3 此前初始化失败，已禁用语义预标注")
            return
        if self.current_image is None:
            return
        if self._sam_model is None:
            if not self._load_sam3():
                self._sam_failed = True
                return
        print(f"使用 SAM3 对 '{self.sam3_text}' 做语义预标注…")
        try:
            mask = self._predict_sam3_mask(self.current_image, self.sam3_text)
        except Exception as exc:
            print(f"SAM3 推理失败: {exc}")
            return
        if mask is None or int(mask.sum()) == 0:
            print("SAM3 未返回有效 mask")
            return
        self._push_undo()
        self.current_mask = np.maximum(self.current_mask, mask.astype(np.uint8)).astype(np.uint8)
        self._mask_version += 1
        self._display_dirty = True
        print("已合并 SAM3 预标注结果")

    def _load_sam3(self):
        resolved = ensure_sam3_model(self.sam3_model_path)
        if resolved is None:
            print("未配置或无法获得 SAM3 权重；请用 --sam3_model 指定路径")
            return False
        try:
            from ultralytics.models.sam import SAM3SemanticPredictor
        except Exception as exc:
            print(f"加载 ultralytics.SAM3SemanticPredictor 失败: {exc}")
            return False
        try:
            overrides = dict(
                model=str(resolved),
                task="segment",
                mode="predict",
                conf=0.4,
                imgsz=1024,
                save=False,
                verbose=False,
                half=True,
            )
            self._sam_model = SAM3SemanticPredictor(overrides=overrides)
        except Exception as exc:
            print(f"初始化 SAM3SemanticPredictor 失败: {exc}")
            return False
        print(f"SAM3 语义预测器已就绪: {resolved}")
        return True

    def _predict_sam3_mask(self, image, text):
        """图像级文本语义分割：走 SAM3SemanticPredictor.__call__(source=..., text=[...])。"""
        predictor = self._sam_model
        # OpenCV BGR 直接喂，ultralytics 内部会处理
        results = predictor(source=image, text=[text], stream=False)
        return self._merge_results_masks(results, image.shape[:2])

    @staticmethod
    def _merge_results_masks(results, target_shape):
        if results is None:
            return None
        try:
            iterator = list(results)
        except TypeError:
            iterator = [results]
        merged = None
        H, W = target_shape
        for r in iterator:
            masks = getattr(r, "masks", None)
            if masks is None:
                continue
            data = getattr(masks, "data", None)
            if data is None:
                continue
            if hasattr(data, "detach"):
                data = data.detach().cpu().numpy()
            data = np.asarray(data)
            if data.ndim == 2:
                data = data[None, ...]
            for m in data:
                m = (m > 0.5).astype(np.uint8)
                if m.shape != (H, W):
                    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
                merged = m if merged is None else np.maximum(merged, m)
        return merged

    # --------------------------------------------------------- 已保存 mask --
    def _delete_saved_mask(self, mask_path):
        if mask_path.exists():
            mask_path.unlink()
            self.saved_mask_count = max(0, self.saved_mask_count - 1)
            print(f"已删除 mask: {mask_path}")
        else:
            print("当前图片还没有已保存的 mask")
        if self.current_image is not None:
            h, w = self.current_image.shape[:2]
            self.loaded_mask = None
            self.current_mask = np.zeros((h, w), dtype=np.uint8)
            self.undo_stack = []
            self.redo_stack = []
            self._mask_version += 1
        self._display_dirty = True

    # ------------------------------------------------------------ 视图逻辑 --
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
        self._display_dirty = True

    def _reset_view(self):
        self.viewport_x = 0
        self.viewport_y = 0
        self.fit_scale = self._get_fit_scale()
        self.min_scale = self.fit_scale
        self.scale = self.fit_scale
        self._display_dirty = True

    def _get_fit_scale(self):
        h, w = self.current_image.shape[:2]
        available_w = max(1, self.display_width)
        # 不为底栏预留空间；底栏是叠加层，隐藏时应可操作到最底部像素
        available_h = max(1, self.display_height - 8)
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
            self.current_image is None
            or x < self.render_offset_x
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

    # --------------------------------------------------------- 帮助面板/UI --
    def _get_help_panel_geometry(self, canvas):
        canvas_h, canvas_w = canvas.shape[:2]
        font_scale = max(0.38, min(0.58, canvas_w / 1800.0, canvas_h / 1100.0))
        line_height = max(18, int(round(24 * font_scale / 0.6)))
        panel_width = max(260, min(int(canvas_w * 0.46), canvas_w - 20))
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
        # 仅在 show_help=True（即显示 UI 面板）时拦截底部状态栏区域
        if self.show_help and y >= max(canvas_h - STATUS_BAR_HEIGHT, 0):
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

    # ------------------------------------------------------------ 画面渲染 --
    def _get_resized_image_cached(self):
        if (
            self._cached_resized_image is not None
            and self._cached_resized_scale == self.scale
        ):
            return self._cached_resized_image
        self._cached_resized_image = self._get_resized_image()
        self._cached_resized_scale = self.scale
        # scale 变化时同步作废 overlay 缓存
        self._cached_overlay_canvas = None
        self._cached_overlay_key = None
        return self._cached_resized_image

    def _get_overlay_canvas_cached(self):
        """返回 resized 底图 + committed mask overlay 的整幅画布（未裁剪 viewport）。"""
        key = (self.scale, self._mask_version, bool(self.show_mask))
        if self._cached_overlay_canvas is not None and self._cached_overlay_key == key:
            return self._cached_overlay_canvas
        base = self._get_resized_image_cached()
        canvas = base.copy()
        if self.show_mask and self.current_mask is not None and self.current_mask.any():
            mask_vis = cv2.resize(
                self.current_mask,
                (canvas.shape[1], canvas.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            # 绿色 mask overlay（BGR 里的 G 通道）
            sel = mask_vis > 0
            if sel.any():
                canvas[sel] = (canvas[sel].astype(np.float32) * 0.65
                               + np.array([0, 255, 0], dtype=np.float32) * 0.35
                               ).astype(np.uint8)
        self._cached_overlay_canvas = canvas
        self._cached_overlay_key = key
        return canvas

    def _refresh_preview(self):
        if self.current_image is None:
            return
        base = self._get_overlay_canvas_cached()

        # 当前笔触单独叠画：只处理 mask 改动 + 正在进行的笔触，避免全图重算
        if self.active_stroke is not None and self.active_stroke.any():
            canvas = base.copy()
            stroke_vis = cv2.resize(
                self.active_stroke,
                (canvas.shape[1], canvas.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            sel = stroke_vis > 0
            if sel.any():
                if self.eraser_mode:
                    # 橡皮预览：笔触覆盖处 mask 抠掉（显示成底图 + 红色描边提示）
                    canvas[sel] = base[sel]  # 先还原到底图（去掉绿色 mask）
                    # 再叠一层红色提示
                    canvas[sel] = (canvas[sel].astype(np.float32) * 0.55
                                   + np.array([0, 0, 255], dtype=np.float32) * 0.45
                                   ).astype(np.uint8)
                else:
                    # 画笔预览：黄色描边
                    canvas[sel] = (canvas[sel].astype(np.float32) * 0.55
                                   + np.array([0, 255, 255], dtype=np.float32) * 0.45
                                   ).astype(np.uint8)
        elif self.polygon_mode and self.polygon_points:
            canvas = base.copy()
        elif self.rect_mode and self.rect_points:
            canvas = base.copy()
        else:
            canvas = base  # 无笔触时直接引用缓存，零拷贝；下面 crop 会做 copy

        # 多边形预览：在 resized overlay canvas 坐标系叠加点/连线/填充提示
        if self.polygon_mode and self.polygon_points:
            if canvas is base:
                canvas = base.copy()
            self._draw_polygon_preview(canvas)
        if self.rect_mode and self.rect_points:
            if canvas is base:
                canvas = base.copy()
            self._draw_rectangle_preview(canvas)

        canvas = self._crop_to_viewport(canvas)

        # 笔刷光标（在裁剪后的视口上画，使用显示坐标）
        self._draw_brush_cursor(canvas)

        if self.show_help:
            canvas = self._draw_help_panel(canvas)

        # h 关闭帮助时，同时隐藏底部状态栏，避免遮挡最底部像素
        if self.show_help:
            overlay = canvas.copy()
            cv2.rectangle(
                overlay,
                (0, canvas.shape[0] - STATUS_BAR_HEIGHT),
                (canvas.shape[1], canvas.shape[0]),
                (20, 20, 20),
                -1,
            )
            canvas = cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0)

            tool = "ERASER" if self.eraser_mode else "BRUSH"
            if self.polygon_mode:
                tool = f"POLY({len(self.polygon_points)})/{tool}"
            elif self.rect_mode:
                tool = f"RECT({len(self.rect_points)})/{tool}"
            cv2.putText(
                canvas,
                (
                    f"tool: {tool} | brush: {self.brush_size}px | zoom: {self.scale:.2f} | "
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
                    f"saved masks: {self.saved_mask_count} | "
                    f"remaining: {max(self.total_images - self.current_index, 0)}"
                ),
                (10, max(canvas.shape[0] - 34, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )

        self.current_display = canvas

    def _draw_brush_cursor(self, canvas):
        if self.cursor_x is None or self.cursor_y is None:
            return
        if self._is_click_in_overlay(self.cursor_x, self.cursor_y):
            return
        cx, cy = self.cursor_x, self.cursor_y
        # 笔刷在图像坐标的像素尺寸，转换成显示像素（方形）
        half_display = max(1, int(round((self.brush_size / 2) * self.scale)))
        if self.polygon_mode or self.rect_mode:
            color = (0, 0, 255) if self.eraser_mode else (0, 255, 255)
        else:
            color = (0, 0, 255) if self.eraser_mode else (255, 255, 255)
        cv2.rectangle(
            canvas,
            (cx - half_display, cy - half_display),
            (cx + half_display, cy + half_display),
            color,
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (cx - 1, cy - 1), (cx + 1, cy + 1), color, -1, cv2.LINE_AA)

    def _draw_polygon_preview(self, canvas):
        """在 resized overlay canvas 上画多边形点 / 连线 / 跟随鼠标的下一段。"""
        if not self.polygon_points:
            return
        ch, cw = canvas.shape[:2]

        def to_canvas(pt):
            return (
                int(round(pt[0] * self.scale)),
                int(round(pt[1] * self.scale)),
            )

        pts_canvas = [to_canvas(p) for p in self.polygon_points]

        # 当前光标位置作为预览终点（如果有效）
        cursor_pt = None
        if self.cursor_x is not None and self.cursor_y is not None and not self._is_click_in_overlay(
            self.cursor_x, self.cursor_y
        ):
            img_pt = self._display_to_image_coords(self.cursor_x, self.cursor_y)
            if img_pt is not None:
                cursor_pt = to_canvas(img_pt)

        color_fill = (0, 0, 255) if self.eraser_mode else (0, 255, 255)
        color_line = (0, 0, 255) if self.eraser_mode else (0, 255, 255)

        preview_pts = list(pts_canvas)
        if cursor_pt is not None:
            preview_pts_with_cursor = preview_pts + [cursor_pt]
        else:
            preview_pts_with_cursor = preview_pts

        # >= 3 个点时：半透明填充预览（包含光标点作为实时多边形）
        if len(preview_pts_with_cursor) >= 3:
            overlay = canvas.copy()
            poly = np.array(preview_pts_with_cursor, dtype=np.int32)
            cv2.fillPoly(overlay, [poly], color_fill)
            cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, dst=canvas)

        # 已有点之间的连线
        for i in range(len(pts_canvas) - 1):
            cv2.line(canvas, pts_canvas[i], pts_canvas[i + 1], color_line, 2, cv2.LINE_AA)

        # 从最后一个已确认点到光标的虚线段（用较细线代替虚线）
        if cursor_pt is not None and pts_canvas:
            cv2.line(canvas, pts_canvas[-1], cursor_pt, color_line, 1, cv2.LINE_AA)
            # >=2 个点 + 光标时，再画"闭合线"到第一点
            if len(pts_canvas) >= 2:
                cv2.line(canvas, cursor_pt, pts_canvas[0], color_line, 1, cv2.LINE_AA)
        elif len(pts_canvas) >= 3:
            # 没光标但已有 3 点：画闭合线
            cv2.line(canvas, pts_canvas[-1], pts_canvas[0], color_line, 1, cv2.LINE_AA)

        # 每个已确认点画一个小方块
        for p in pts_canvas:
            cv2.rectangle(
                canvas,
                (p[0] - 3, p[1] - 3),
                (p[0] + 3, p[1] + 3),
                (255, 255, 255),
                -1,
                cv2.LINE_AA,
            )
            cv2.rectangle(
                canvas,
                (p[0] - 3, p[1] - 3),
                (p[0] + 3, p[1] + 3),
                color_line,
                1,
                cv2.LINE_AA,
            )

    def _draw_rectangle_preview(self, canvas):
        """在 resized overlay canvas 上预览两点矩形。"""
        if not self.rect_points:
            return

        def to_canvas(pt):
            return (
                int(round(pt[0] * self.scale)),
                int(round(pt[1] * self.scale)),
            )

        p0 = to_canvas(self.rect_points[0])
        p1 = None
        if self.cursor_x is not None and self.cursor_y is not None and not self._is_click_in_overlay(
            self.cursor_x, self.cursor_y
        ):
            img_pt = self._display_to_image_coords(self.cursor_x, self.cursor_y)
            if img_pt is not None:
                p1 = to_canvas(img_pt)
        if p1 is None:
            p1 = p0

        xa, xb = sorted((p0[0], p1[0]))
        ya, yb = sorted((p0[1], p1[1]))
        color = (0, 0, 255) if self.eraser_mode else (0, 255, 255)

        overlay = canvas.copy()
        cv2.rectangle(overlay, (xa, ya), (xb, yb), color, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, dst=canvas)
        cv2.rectangle(canvas, (xa, ya), (xb, yb), color, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (p0[0] - 3, p0[1] - 3), (p0[0] + 3, p0[1] + 3), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (p0[0] - 3, p0[1] - 3), (p0[0] + 3, p0[1] + 3), color, 1, cv2.LINE_AA)

    # ---------------------------------------------------------- 预览保存 --
    def _save_preview(self, mask_path):
        preview = self.current_image.copy()
        if self.current_mask is not None:
            overlay = np.zeros_like(preview)
            overlay[:, :, 1] = 255
            alpha = 0.35
            preview = np.where(
                self.current_mask[..., None] > 0,
                (1 - alpha) * preview + alpha * overlay,
                preview,
            ).astype(np.uint8)
        preview_path = self.preview_dir / f"{mask_path.stem}_overlay.png"
        cv2.imwrite(str(preview_path), preview)

    # ----------------------------------------------------------- 进度持久化 --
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
        self.progress_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _clear_progress(self):
        if self.progress_path.exists():
            self.progress_path.unlink()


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
    parser = argparse.ArgumentParser(
        description="纯画笔 mask 标注工具：左键画、右键删区域、e 切橡皮擦、g 可选 SAM3 预标注"
    )
    parser.add_argument("--data_root", default=None, help="数据根目录，要求包含 image/ 和 mask/")
    parser.add_argument("--image_dir", default=None, help="图片目录，不传 mask_dir 则保存到同级 mask/")
    parser.add_argument("--mask_dir", default=None, help="mask 保存目录")
    parser.add_argument("--display_width", type=int, default=1600, help="显示窗口宽度")
    parser.add_argument("--display_height", type=int, default=1000, help="显示窗口高度")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有 mask（默认跳过已标注）")
    parser.add_argument("--restart", action="store_true", help="忽略上次进度")
    parser.add_argument(
        "--sam3_model",
        default=str(DEFAULT_SAM3_WEIGHTS),
        help="SAM3 权重路径（用于 g 键的 glass 语义预标注，找不到时按 g 会提示）",
    )
    parser.add_argument(
        "--sam3_text", default="glass", help="SAM3 语义预标注使用的文本概念"
    )
    args = parser.parse_args()

    image_dir, mask_dir = resolve_dirs(args.data_root, args.image_dir, args.mask_dir)
    if not image_dir.exists():
        raise RuntimeError(f"图片目录不存在: {image_dir}")

    labeler = BrushMaskLabeler(
        image_dir=image_dir,
        mask_dir=mask_dir,
        display_width=args.display_width,
        display_height=args.display_height,
        skip_existing=not args.overwrite,
        restart=args.restart,
        sam3_model_path=args.sam3_model,
        sam3_text=args.sam3_text,
    )
    labeler.run()


if __name__ == "__main__":
    main()
