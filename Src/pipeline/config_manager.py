from __future__ import annotations

from pathlib import Path
from typing import Any

from .task_paths import TaskPaths, task_paths, video_id_from_file
from .utils import dump_yaml, ensure_dir, load_yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def load_task_bundle(root: Path, task_id: str) -> tuple[TaskPaths, dict[str, Any], dict[str, Any]]:
    paths = task_paths(root, task_id)
    if not paths.base_config_file.exists():
        raise RuntimeError(f"缺少基础配置文件: {paths.base_config_file}")
    if not paths.task_config_file.exists():
        raise RuntimeError(f"缺少任务配置文件: {paths.task_config_file}")
    if not paths.state_file.exists():
        raise RuntimeError(f"缺少任务状态文件: {paths.state_file}")

    base_cfg = load_yaml(paths.base_config_file)
    task_cfg = load_yaml(paths.task_config_file)
    state_cfg = load_yaml(paths.state_file)

    if "videos" in task_cfg:
        raise RuntimeError(f"task.yaml 不允许包含 videos，请改写到 {paths.state_file}")
    forbidden_overrides = [
        ("extract_frames", "output_root"),
        ("sam2_label", "output_root"),
        ("mask_to_yolo", "output_root"),
        ("train_yolov8", "project_dir"),
    ]
    for section, key in forbidden_overrides:
        section_cfg = task_cfg.get(section, {})
        if isinstance(section_cfg, dict) and key in section_cfg:
            raise RuntimeError(f"task.yaml 不允许覆写 {section}.{key}，输出目录由任务名自动推导")

    merged = deep_merge(base_cfg, task_cfg)
    merged = deep_merge(merged, state_cfg)
    merged["task"] = {"id": task_id}
    merged["_root"] = root
    return paths, merged, state_cfg


def default_state_for_asset_dir(paths: TaskPaths) -> dict[str, Any]:
    videos = []
    existing_ids: set[str] = set()
    for video_path in sorted(paths.asset_root.iterdir()) if paths.asset_root.exists() else []:
        if not video_path.is_file() or video_path.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}:
            continue
        base_id = video_id_from_file(video_path)
        video_id = base_id
        suffix = 2
        while video_id in existing_ids:
            video_id = f"{base_id}_{suffix}"
            suffix += 1
        existing_ids.add(video_id)
        videos.append(
            {
                "video_id": video_id,
                "video_file": video_path.name,
                "start_sec": 0,
                "end_sec": None,
                "prompts": [],
            }
        )
    return {"videos": videos}


def init_task_files(root: Path, task_id: str, classes: list[str]) -> TaskPaths:
    paths = task_paths(root, task_id)
    if paths.task_root.exists():
        raise RuntimeError(f"任务已存在: {paths.task_root}")
    ensure_dir(paths.task_root)
    ensure_dir(paths.asset_root)
    dump_yaml(
        paths.task_config_file,
        {
            "classes": classes,
            "train_yolov8": {
                "name": f"train_{task_id}",
            },
            "export_onnx": {
                "train_name": f"train_{task_id}",
            },
        },
    )
    dump_yaml(paths.state_file, {"videos": []})
    return paths
