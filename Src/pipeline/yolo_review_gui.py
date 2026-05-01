from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from .task_paths import task_paths_from_config
from .utils import load_yaml


@dataclass
class YoloBox:
    class_id: int
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass
class ImageItem:
    split: str
    image_path: Path
    label_path: Path


class YoloReviewGUI:
    def __init__(self, config_path: Path):
        self.config_path = config_path
        self.cfg = load_yaml(config_path)
        self.root = config_path.parent.parent
        self.paths = task_paths_from_config({**self.cfg, "_root": self.root})
        self.classes: list[str] = list(self.cfg.get("classes", []))
        if not self.classes:
            raise RuntimeError("config.yaml 缺少 classes")

        self.yolo_root = self.paths.yolo_root
        self.items = self._load_items()
        if not self.items:
            raise RuntimeError(f"未发现YOLO数据集图片: {self.yolo_root}")

        self.current_idx = 0
        self.current_class_id = 0
        self.window_name = "YOLO Review GUI"

        self.boxes_by_label: dict[Path, list[YoloBox]] = {}
        self.selected_idx: int | None = None

        self.base_image = None
        self.display_image = None
        self.display_h = 0
        self.display_w = 0
        self.image_h = 0
        self.image_w = 0
        self.scale = 1.0

        self.drag_mode: str | None = None
        self.drag_start: tuple[int, int] | None = None
        self.drag_anchor_box: YoloBox | None = None
        self.drag_handle: str | None = None
        self.preview_box: YoloBox | None = None

    def _load_items(self) -> list[ImageItem]:
        items: list[ImageItem] = []
        for split in ("train", "val"):
            img_dir = self.yolo_root / "images" / split
            lbl_dir = self.yolo_root / "labels" / split
            if not img_dir.exists():
                continue
            for image_path in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}):
                items.append(ImageItem(split=split, image_path=image_path, label_path=lbl_dir / f"{image_path.stem}.txt"))
        return items

    def _load_boxes(self, item: ImageItem) -> list[YoloBox]:
        if item.label_path in self.boxes_by_label:
            return self.boxes_by_label[item.label_path]

        boxes: list[YoloBox] = []
        if item.label_path.exists():
            for line in item.label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                class_id = int(float(parts[0]))
                cx, cy, bw, bh = [float(v) for v in parts[1:]]
                x1 = int(round((cx - bw / 2.0) * self.image_w))
                y1 = int(round((cy - bh / 2.0) * self.image_h))
                x2 = int(round((cx + bw / 2.0) * self.image_w)) - 1
                y2 = int(round((cy + bh / 2.0) * self.image_h)) - 1
                boxes.append(self._clamp_box(YoloBox(class_id=class_id, x1=x1, y1=y1, x2=x2, y2=y2)))
        self.boxes_by_label[item.label_path] = boxes
        return boxes

    def _save_boxes(self, item: ImageItem) -> None:
        lines: list[str] = []
        for box in self.boxes_by_label.get(item.label_path, []):
            bw = max(1, box.x2 - box.x1 + 1)
            bh = max(1, box.y2 - box.y1 + 1)
            cx = box.x1 + bw / 2.0
            cy = box.y1 + bh / 2.0
            lines.append(
                f"{box.class_id} {cx / self.image_w:.6f} {cy / self.image_h:.6f} {bw / self.image_w:.6f} {bh / self.image_h:.6f}"
            )
        item.label_path.parent.mkdir(parents=True, exist_ok=True)
        with item.label_path.open("w", encoding="utf-8") as f:
            if lines:
                f.write("\n".join(lines) + "\n")

    def _load_current_image(self) -> None:
        item = self.items[self.current_idx]
        image = cv2.imread(str(item.image_path))
        if image is None:
            raise RuntimeError(f"无法打开图片: {item.image_path}")
        self.base_image = image
        self.image_h, self.image_w = image.shape[:2]
        self.scale = min(1.0, 1440.0 / self.image_w, 900.0 / self.image_h)
        self.selected_idx = None
        self.drag_mode = None
        self.drag_start = None
        self.drag_anchor_box = None
        self.drag_handle = None
        self.preview_box = None
        self._load_boxes(item)

    @staticmethod
    def _color_of_class(class_id: int) -> tuple[int, int, int]:
        palette = [
            (0, 255, 0),
            (0, 200, 255),
            (255, 180, 0),
            (255, 0, 180),
            (180, 255, 0),
            (0, 180, 255),
            (255, 0, 0),
            (0, 0, 255),
        ]
        return palette[class_id % len(palette)]

    def _clamp_box(self, box: YoloBox) -> YoloBox:
        x1 = max(0, min(box.x1, self.image_w - 1))
        y1 = max(0, min(box.y1, self.image_h - 1))
        x2 = max(0, min(box.x2, self.image_w - 1))
        y2 = max(0, min(box.y2, self.image_h - 1))
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        return YoloBox(class_id=box.class_id, x1=x1, y1=y1, x2=x2, y2=y2)

    def _image_pt(self, x: int, y: int) -> tuple[int, int]:
        if self.scale <= 0:
            return x, y

        ix = int(round(x / self.scale))
        iy = int(round(y / self.scale))
        return max(0, min(ix, self.image_w - 1)), max(0, min(iy, self.image_h - 1))

    def _draw_box(self, canvas, box: YoloBox, selected: bool) -> None:
        color = self._color_of_class(box.class_id)
        p1 = (box.x1, box.y1)
        p2 = (box.x2, box.y2)
        thickness = 3 if selected else 2
        cv2.rectangle(canvas, p1, p2, color, thickness)
        text = f"{box.class_id}:{self.classes[box.class_id]}"
        cv2.putText(canvas, text, (p1[0], max(20, p1[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        if selected:
            for hx, hy in self._handle_points(box).values():
                hsx, hsy = hx, hy
                cv2.rectangle(canvas, (hsx - 4, hsy - 4), (hsx + 4, hsy + 4), (255, 255, 255), -1)
                cv2.rectangle(canvas, (hsx - 4, hsy - 4), (hsx + 4, hsy + 4), color, 1)

    def _handle_points(self, box: YoloBox) -> dict[str, tuple[int, int]]:
        cx = (box.x1 + box.x2) // 2
        cy = (box.y1 + box.y2) // 2
        return {
            "tl": (box.x1, box.y1),
            "tr": (box.x2, box.y1),
            "bl": (box.x1, box.y2),
            "br": (box.x2, box.y2),
            "tm": (cx, box.y1),
            "bm": (cx, box.y2),
            "ml": (box.x1, cy),
            "mr": (box.x2, cy),
        }

    def _hit_handle(self, box: YoloBox, x: int, y: int) -> str | None:
        tol = max(8, int(round(10 / max(self.scale, 1e-6))))
        for name, (hx, hy) in self._handle_points(box).items():
            if abs(x - hx) <= tol and abs(y - hy) <= tol:
                return name
        return None

    @staticmethod
    def _point_in_box(box: YoloBox, x: int, y: int) -> bool:
        return box.x1 <= x <= box.x2 and box.y1 <= y <= box.y2

    def _pick_box(self, x: int, y: int) -> int | None:
        boxes = self.boxes_by_label[self.items[self.current_idx].label_path]
        for idx in range(len(boxes) - 1, -1, -1):
            if self._point_in_box(boxes[idx], x, y):
                return idx
        return None

    def _apply_resize(self, box: YoloBox, handle: str, x: int, y: int) -> YoloBox:
        resized = YoloBox(class_id=box.class_id, x1=box.x1, y1=box.y1, x2=box.x2, y2=box.y2)
        if "l" in handle:
            resized.x1 = x
        if "r" in handle:
            resized.x2 = x
        if "t" in handle:
            resized.y1 = y
        if "b" in handle:
            resized.y2 = y
        if handle == "tm":
            resized.y1 = y
        elif handle == "bm":
            resized.y2 = y
        elif handle == "ml":
            resized.x1 = x
        elif handle == "mr":
            resized.x2 = x
        return self._clamp_box(resized)

    def _current_boxes(self) -> list[YoloBox]:
        return self.boxes_by_label[self.items[self.current_idx].label_path]

    def _draw_overlay(self):
        canvas = self.base_image.copy()
        boxes = self._current_boxes()
        for idx, box in enumerate(boxes):
            self._draw_box(canvas, box, idx == self.selected_idx)
        if self.preview_box is not None:
            self._draw_box(canvas, self.preview_box, selected=True)

        item = self.items[self.current_idx]
        info1 = f"Image[{self.current_idx+1}/{len(self.items)}] Split={item.split} File={item.image_path.name}"
        info2 = f"Boxes={len(boxes)} Selected={self.selected_idx if self.selected_idx is not None else '-'} CreateClass={self.current_class_id}:{self.classes[self.current_class_id]}"
        info3 = "Keys: a/d prev/next | [/ ] class | drag empty=new | drag box=move | drag handle=resize | x delete | c clear | S save | q quit"
        info4 = "Tips: click box to select, selected box can change class with [ or ]"
        cv2.putText(canvas, info1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, info2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, info3, (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, info4, (10, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1, cv2.LINE_AA)

        if self.scale < 1.0:
            self.display_image = cv2.resize(
                canvas,
                (int(round(self.image_w * self.scale)), int(round(self.image_h * self.scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            self.display_image = canvas
        self.display_h, self.display_w = self.display_image.shape[:2]

    def _save_current(self) -> None:
        self._save_boxes(self.items[self.current_idx])

    def _save_all(self) -> None:
        current_shape = (self.image_w, self.image_h)
        for item in self.items:
            image = cv2.imread(str(item.image_path))
            if image is None:
                continue
            self.image_h, self.image_w = image.shape[:2]
            self._load_boxes(item)
            self._save_boxes(item)
        self.image_w, self.image_h = current_shape

    def _select_box(self, x: int, y: int) -> None:
        self.selected_idx = self._pick_box(x, y)
        if self.selected_idx is not None:
            self.current_class_id = self._current_boxes()[self.selected_idx].class_id

    def _on_mouse(self, event, x, y, flags, param):
        _ = flags
        _ = param
        ix, iy = self._image_pt(x, y)
        boxes = self._current_boxes()

        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (ix, iy)
            self.preview_box = None
            if self.selected_idx is not None and 0 <= self.selected_idx < len(boxes):
                handle = self._hit_handle(boxes[self.selected_idx], ix, iy)
                if handle is not None:
                    self.drag_mode = "resize"
                    self.drag_handle = handle
                    self.drag_anchor_box = YoloBox(**vars(boxes[self.selected_idx]))
                    return
            picked = self._pick_box(ix, iy)
            if picked is not None:
                self.selected_idx = picked
                self.current_class_id = boxes[picked].class_id
                self.drag_mode = "move"
                self.drag_anchor_box = YoloBox(**vars(boxes[picked]))
                return
            self.selected_idx = None
            self.drag_mode = "create"
            self.preview_box = YoloBox(class_id=self.current_class_id, x1=ix, y1=iy, x2=ix, y2=iy)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_mode and self.drag_start:
            if self.drag_mode == "create" and self.preview_box is not None:
                self.preview_box = self._clamp_box(
                    YoloBox(
                        class_id=self.current_class_id,
                        x1=self.drag_start[0],
                        y1=self.drag_start[1],
                        x2=ix,
                        y2=iy,
                    )
                )
            elif self.drag_mode == "move" and self.drag_anchor_box is not None and self.selected_idx is not None:
                dx = ix - self.drag_start[0]
                dy = iy - self.drag_start[1]
                moved = YoloBox(
                    class_id=self.drag_anchor_box.class_id,
                    x1=self.drag_anchor_box.x1 + dx,
                    y1=self.drag_anchor_box.y1 + dy,
                    x2=self.drag_anchor_box.x2 + dx,
                    y2=self.drag_anchor_box.y2 + dy,
                )
                boxes[self.selected_idx] = self._clamp_box(moved)
            elif self.drag_mode == "resize" and self.drag_anchor_box is not None and self.selected_idx is not None and self.drag_handle:
                boxes[self.selected_idx] = self._apply_resize(self.drag_anchor_box, self.drag_handle, ix, iy)
        elif event == cv2.EVENT_LBUTTONUP:
            if self.drag_mode == "create" and self.preview_box is not None:
                if (self.preview_box.x2 - self.preview_box.x1) >= 3 and (self.preview_box.y2 - self.preview_box.y1) >= 3:
                    boxes.append(self.preview_box)
                    self.selected_idx = len(boxes) - 1
                    self._save_current()
                else:
                    self._select_box(ix, iy)
            elif self.drag_mode in {"move", "resize"}:
                self._save_current()
            self.drag_mode = None
            self.drag_start = None
            self.drag_anchor_box = None
            self.drag_handle = None
            self.preview_box = None

    def run(self) -> dict[str, Any]:
        self._load_current_image()
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window_name, self._on_mouse)

        while True:
            self._draw_overlay()
            cv2.imshow(self.window_name, self.display_image)

            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                continue

            if key == ord("q"):
                self._save_all()
                break
            if key == ord("S"):
                self._save_all()
            elif key == ord("d"):
                self._save_current()
                self.current_idx = min(self.current_idx + 1, len(self.items) - 1)
                self._load_current_image()
            elif key == ord("a"):
                self._save_current()
                self.current_idx = max(self.current_idx - 1, 0)
                self._load_current_image()
            elif key == ord("]"):
                self.current_class_id = (self.current_class_id + 1) % len(self.classes)
                if self.selected_idx is not None:
                    self._current_boxes()[self.selected_idx].class_id = self.current_class_id
                    self._save_current()
            elif key == ord("["):
                self.current_class_id = (self.current_class_id - 1) % len(self.classes)
                if self.selected_idx is not None:
                    self._current_boxes()[self.selected_idx].class_id = self.current_class_id
                    self._save_current()
            elif key == ord("x") and self.selected_idx is not None:
                boxes = self._current_boxes()
                if 0 <= self.selected_idx < len(boxes):
                    boxes.pop(self.selected_idx)
                    self.selected_idx = None
                    self._save_current()
            elif key == ord("c"):
                self.boxes_by_label[self.items[self.current_idx].label_path] = []
                self.selected_idx = None
                self._save_current()

        cv2.destroyAllWindows()
        return {
            "dataset_root": str(self.yolo_root),
            "total_images": len(self.items),
            "classes": self.classes,
        }


def run_yolo_review_gui(config_path: Path) -> dict[str, Any]:
    gui = YoloReviewGUI(config_path)
    return gui.run()
