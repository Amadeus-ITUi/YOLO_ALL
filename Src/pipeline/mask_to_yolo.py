from __future__ import annotations

import math
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .utils import dump_yaml, ensure_dir, list_images_sorted, load_json, yolo_bbox_norm


def mask_to_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def build_yolo_dataset(
    raw_frames_root: Path,
    ann_root: Path,
    yolo_root: Path,
    class_names: list[str],
    video_ids: list[str],
    min_area_ratio: float,
    val_ratio: float,
    image_mode: str = "hardlink",
) -> dict[str, Any]:
    if yolo_root.exists():
        shutil.rmtree(yolo_root)

    img_train = ensure_dir(yolo_root / "images" / "train")
    img_val = ensure_dir(yolo_root / "images" / "val")
    lbl_train = ensure_dir(yolo_root / "labels" / "train")
    lbl_val = ensure_dir(yolo_root / "labels" / "val")

    report = {
        "total_images": 0,
        "empty_images": 0,
        "small_box_filtered": 0,
        "oob_clipped": 0,
        "image_mode": image_mode,
        "hardlink_fallback_copies": 0,
        "video_ids": video_ids,
        "missing_annotations": [],
        "class_counts": defaultdict(int),
    }

    for video_id in video_ids:
        video_dir = ann_root / video_id
        meta_path = video_dir / "annotations.json"
        if not meta_path.exists():
            report["missing_annotations"].append(video_id)
            continue

        meta = load_json(meta_path)
        frame_files = list_images_sorted(raw_frames_root / video_id)

        per_frame = defaultdict(list)
        for r in meta.get("records", []):
            per_frame[r["frame_index"]].append(r)

        split_idx = max(1, int(math.floor(len(frame_files) * (1 - val_ratio))))

        for fi, frame_path in enumerate(frame_files):
            img = cv2.imread(str(frame_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            ann_lines: list[str] = []

            for rec in per_frame.get(fi, []):
                class_id = int(rec["class_id"])
                mask = cv2.imread(rec["mask_file"], cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    continue
                box = mask_to_bbox(mask)
                if box is None:
                    continue
                x1, y1, x2, y2 = box

                x1c, y1c = max(0, x1), max(0, y1)
                x2c, y2c = min(w - 1, x2), min(h - 1, y2)
                if (x1c, y1c, x2c, y2c) != (x1, y1, x2, y2):
                    report["oob_clipped"] += 1

                area = (x2c - x1c + 1) * (y2c - y1c + 1)
                if area / float(w * h) < min_area_ratio:
                    report["small_box_filtered"] += 1
                    continue

                cx, cy, bw, bh = yolo_bbox_norm(x1c, y1c, x2c, y2c, w, h)
                ann_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                report["class_counts"][class_names[class_id]] += 1

            target_split = "train" if fi < split_idx else "val"
            out_img = (img_train if target_split == "train" else img_val) / f"{video_id}_{fi:06d}.jpg"
            out_lbl = (lbl_train if target_split == "train" else lbl_val) / f"{video_id}_{fi:06d}.txt"

            if image_mode == "copy":
                shutil.copy2(frame_path, out_img)
            elif image_mode == "symlink":
                out_img.symlink_to(frame_path.resolve())
            elif image_mode == "hardlink":
                try:
                    os.link(frame_path, out_img)
                except OSError:
                    shutil.copy2(frame_path, out_img)
                    report["hardlink_fallback_copies"] += 1
            else:
                raise RuntimeError(f"未知 image_mode: {image_mode}，可选 copy/hardlink/symlink")

            with out_lbl.open("w", encoding="utf-8") as f:
                if ann_lines:
                    f.write("\n".join(ann_lines) + "\n")
                else:
                    report["empty_images"] += 1

            report["total_images"] += 1

    data_yaml = {
        "path": str(yolo_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: n for i, n in enumerate(class_names)},
    }
    dump_yaml(yolo_root / "data.yaml", data_yaml)
    report["class_counts"] = dict(report["class_counts"])
    return report
