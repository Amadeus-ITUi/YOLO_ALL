from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TaskPaths:
    root: Path
    task_id: str
    asset_root: Path
    raw_frames_root: Path
    sam2_root: Path
    yolo_root: Path
    runs_root: Path
    report_file: Path
    label_backup_root: Path


def _repo_path(root: Path, path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return root / path


def task_id_from_config(cfg: dict[str, Any]) -> str:
    task_cfg = cfg.get("task", {})
    task_id = task_cfg.get("id") if isinstance(task_cfg, dict) else None
    return str(task_id or "task_1")


def task_paths_from_config(cfg: dict[str, Any]) -> TaskPaths:
    root = Path(cfg["_root"])
    task_id = task_id_from_config(cfg)

    extract_cfg = cfg.get("extract_frames", {})
    sam2_cfg = cfg.get("sam2_label", {})
    yolo_cfg = cfg.get("mask_to_yolo", {})
    train_cfg = cfg.get("train_yolov8", {})

    raw_frames_root = _repo_path(root, extract_cfg.get("output_root", f"Dataset/{task_id}/raw_frames"))
    sam2_root = _repo_path(root, sam2_cfg.get("output_root", f"Dataset/{task_id}/annotations_sam2"))
    yolo_root = _repo_path(root, yolo_cfg.get("output_root", f"Dataset/{task_id}/yolo"))
    runs_root = _repo_path(root, train_cfg.get("project_dir", f"Runs/{task_id}"))

    return TaskPaths(
        root=root,
        task_id=task_id,
        asset_root=root / "Asset" / task_id,
        raw_frames_root=raw_frames_root,
        sam2_root=sam2_root,
        yolo_root=yolo_root,
        runs_root=runs_root,
        report_file=root / "Runs" / task_id / "pipeline_report.json",
        label_backup_root=root / "Runs" / task_id / "yolo_label_backups",
    )


def resolve_task_video_path(paths: TaskPaths, video_file: str | Path) -> Path:
    path = Path(video_file)
    if path.is_absolute():
        return path

    root_path = paths.root / path
    if root_path.exists() or (path.parts and path.parts[0] in {"Asset", "Dataset", "Runs", "ThirdParty"}):
        return root_path
    return paths.asset_root / path


def resolve_repo_path(paths: TaskPaths, path_value: str | Path) -> Path:
    return _repo_path(paths.root, path_value)


def video_id_from_file(video_file: Path) -> str:
    return video_file.stem


def list_task_video_files(paths: TaskPaths) -> list[Path]:
    exts = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
    if not paths.asset_root.exists():
        return []
    return sorted([p for p in paths.asset_root.iterdir() if p.is_file() and p.suffix.lower() in exts])
