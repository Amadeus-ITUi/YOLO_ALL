from __future__ import annotations

import shutil
from pathlib import Path

import cv2

from .utils import ensure_dir


def extract_video_frames(
    video_path: Path,
    out_dir: Path,
    fps: float,
    resize_width: int | None,
    resize_height: int | None,
    start_sec: float,
    end_sec: float | None,
    skip_existing: bool = True,
) -> dict:
    existing_images = sorted(out_dir.glob("*.jpg")) if out_dir.exists() else []
    if skip_existing and existing_images:
        return {
            "video": str(video_path),
            "written_frames": 0,
            "out_dir": str(out_dir),
            "skipped": True,
            "skip_reason": "raw frames already exist",
            "existing_frames": len(existing_images),
        }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if source_fps <= 0:
        source_fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    start_idx = max(0, int(start_sec * source_fps))
    end_idx = total_frames - 1 if end_sec is None else min(total_frames - 1, int(end_sec * source_fps))
    if end_idx < start_idx:
        raise ValueError("end_sec 早于 start_sec")

    sample_step = max(1, int(round(source_fps / max(1e-6, fps))))

    if out_dir.exists():
        shutil.rmtree(out_dir)
    ensure_dir(out_dir)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
    idx = start_idx
    out_count = 0

    while idx <= end_idx:
        ok, frame = cap.read()
        if not ok:
            break

        if (idx - start_idx) % sample_step == 0:
            if resize_width and resize_height:
                frame = cv2.resize(frame, (resize_width, resize_height), interpolation=cv2.INTER_AREA)
            out_name = f"{out_count:06d}.jpg"
            cv2.imwrite(str(out_dir / out_name), frame)
            out_count += 1
        idx += 1

    cap.release()
    return {
        "video": str(video_path),
        "source_fps": source_fps,
        "requested_fps": fps,
        "written_frames": out_count,
        "out_dir": str(out_dir),
        "skipped": False,
    }
