from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TaskPaths:
    root: Path
    task_id: str
    config_root: Path
    task_root: Path
    base_config_file: Path
    task_config_file: Path
    state_file: Path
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


def task_paths(root: Path, task_id: str) -> TaskPaths:
    config_root = root / "Src" / "config"
    task_root = root / "Src" / "tasks" / task_id
    raw_frames_root = _repo_path(root, f"Dataset/{task_id}/raw_frames")
    sam2_root = _repo_path(root, f"Dataset/{task_id}/annotations_sam2")
    yolo_root = _repo_path(root, f"Dataset/{task_id}/yolo")
    runs_root = _repo_path(root, f"Runs/{task_id}")
    return TaskPaths(
        root=root,
        task_id=task_id,
        config_root=config_root,
        task_root=task_root,
        base_config_file=config_root / "base.yaml",
        task_config_file=task_root / "task.yaml",
        state_file=task_root / "state.yaml",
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
