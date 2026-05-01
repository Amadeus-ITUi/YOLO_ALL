from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from pipeline.checks import assert_paths_exist
from pipeline.config_manager import init_task_files, load_task_bundle
from pipeline.task_paths import (
    list_task_video_files,
    resolve_repo_path,
    resolve_task_video_path,
    video_id_from_file,
)
from pipeline.utils import dump_json, dump_yaml, ensure_dir


def sync_task_videos(cfg: dict[str, Any], state_cfg: dict[str, Any], state_path: Path) -> dict[str, Any]:
    paths = cfg["_task_paths"]
    raw_existing_videos = list(cfg.get("videos", []))
    existing_videos = []
    removed = []

    for video_cfg in raw_existing_videos:
        video_file = str(video_cfg.get("video_file", ""))
        video_path = resolve_task_video_path(paths, video_file)
        path_obj = Path(video_file)

        # Bare filenames are treated as files under the current task's Asset/<task>.
        # If they no longer exist after switching task, drop the stale entry automatically.
        if not video_path.exists() and not path_obj.is_absolute() and len(path_obj.parts) == 1:
            removed.append(str(video_cfg.get("video_id", video_file)))
            continue

        existing_videos.append(video_cfg)

    existing_files = {str(v.get("video_file", "")) for v in existing_videos}
    existing_ids = {str(v.get("video_id", "")) for v in existing_videos}

    added = []
    for video_path in list_task_video_files(paths):
        if video_path.name in existing_files:
            continue

        base_id = video_id_from_file(video_path)
        video_id = base_id
        suffix = 2
        while video_id in existing_ids:
            video_id = f"{base_id}_{suffix}"
            suffix += 1

        existing_videos.append(
            {
                "video_id": video_id,
                "video_file": video_path.name,
                "start_sec": 0,
                "end_sec": None,
                "prompts": [],
            }
        )
        existing_files.add(video_path.name)
        existing_ids.add(video_id)
        added.append(video_id)

    if added or removed:
        cfg["videos"] = existing_videos
        state_out = dict(state_cfg)
        state_out["videos"] = existing_videos
        dump_yaml(state_path, state_out)
        if removed:
            print(f"[sync_task_videos] removed stale: {', '.join(removed)}")
        print(f"[sync_task_videos] added: {', '.join(added)}")
    return cfg


def cmd_extract_frames(cfg: dict[str, Any]) -> dict[str, Any]:
    from pipeline.extract_frames import extract_video_frames

    paths = cfg["_task_paths"]
    extract_cfg = cfg["extract_frames"]
    videos = cfg["videos"]

    raw_root = ensure_dir(paths.raw_frames_root)
    summary = {}
    for v in videos:
        video_id = v["video_id"]
        video_file = resolve_task_video_path(paths, v["video_file"])
        out_dir = raw_root / video_id
        info = extract_video_frames(
            video_path=video_file,
            out_dir=out_dir,
            fps=float(extract_cfg.get("fps", 4.0)),
            resize_width=extract_cfg.get("resize_width"),
            resize_height=extract_cfg.get("resize_height"),
            start_sec=float(v.get("start_sec", 0.0)),
            end_sec=v.get("end_sec"),
            skip_existing=bool(extract_cfg.get("skip_existing", True)),
        )
        summary[video_id] = info
    return summary


def cmd_sam2_label(cfg: dict[str, Any]) -> dict[str, Any]:
    from pipeline.sam2_label import run_sam2_labeling

    paths = cfg["_task_paths"]
    raw_frames_root = paths.raw_frames_root
    ann_root = paths.sam2_root
    class_names = cfg["classes"]

    assert_paths_exist([raw_frames_root])
    return run_sam2_labeling(
        frames_root=raw_frames_root,
        out_root=ann_root,
        class_names=class_names,
        videos_cfg=cfg["videos"],
        sam2_cfg=cfg["sam2_label"]["sam2"],
        drift_reset_interval=int(cfg["sam2_label"].get("drift_reset_interval", 0)),
        skip_existing=bool(cfg["sam2_label"].get("skip_existing", True)),
    )


def cmd_mask_to_yolo(cfg: dict[str, Any]) -> dict[str, Any]:
    from pipeline.mask_to_yolo import build_yolo_dataset

    paths = cfg["_task_paths"]
    raw_frames_root = paths.raw_frames_root
    ann_root = paths.sam2_root
    yolo_root = paths.yolo_root
    yolo_cfg = cfg["mask_to_yolo"]

    assert_paths_exist([raw_frames_root, ann_root])
    return build_yolo_dataset(
        raw_frames_root=raw_frames_root,
        ann_root=ann_root,
        yolo_root=yolo_root,
        class_names=cfg["classes"],
        video_ids=[str(v["video_id"]) for v in cfg["videos"]],
        min_area_ratio=float(yolo_cfg.get("min_area_ratio", 0.0005)),
        val_ratio=float(yolo_cfg.get("val_ratio", 0.2)),
        image_mode=str(yolo_cfg.get("image_mode", "hardlink")),
    )


def cmd_train(cfg: dict[str, Any]) -> dict[str, Any]:
    from pipeline.train_yolov8 import train_yolov8

    paths = cfg["_task_paths"]
    train_cfg = cfg["train_yolov8"]
    data_yaml_cfg = train_cfg.get("data_yaml")
    data_yaml = resolve_repo_path(paths, data_yaml_cfg) if data_yaml_cfg else paths.yolo_root / "data.yaml"
    runs_dir = ensure_dir(paths.runs_root)
    assert_paths_exist([data_yaml])
    return train_yolov8(data_yaml, runs_dir, train_cfg)


def cmd_export(cfg: dict[str, Any]) -> dict[str, Any]:
    from pipeline.export_onnx import export_to_onnx

    paths = cfg["_task_paths"]
    export_cfg = cfg["export_onnx"]
    weight_cfg = export_cfg.get("weight_path")
    train_name = export_cfg.get("train_name", cfg.get("train_yolov8", {}).get("name", f"train_{paths.task_id}"))
    weight = resolve_repo_path(paths, weight_cfg) if weight_cfg else paths.runs_root / train_name / "weights" / "best.pt"
    assert_paths_exist([weight])
    return export_to_onnx(weight, export_cfg)


def cmd_prompt_gui(cfg: dict[str, Any]) -> dict[str, Any]:
    from pipeline.prompt_gui import run_prompt_gui

    return run_prompt_gui(cfg, cfg["_task_paths"], cfg["_state_path"])


def cmd_yolo_review_gui(cfg: dict[str, Any]) -> dict[str, Any]:
    from pipeline.yolo_review_gui import run_yolo_review_gui

    return run_yolo_review_gui(cfg, cfg["_task_paths"])


def cmd_clear_yolo_labels(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    from pipeline.yolo_label_tools import ClearYoloLabelsOptions, clear_yolo_labels

    paths = cfg["_task_paths"]
    options = ClearYoloLabelsOptions(
        all_labels=bool(args.all),
        class_id=args.class_id,
        class_name=args.class_name,
        dry_run=bool(args.dry_run),
        backup=not bool(args.no_backup),
    )
    return clear_yolo_labels(
        yolo_root=paths.yolo_root,
        class_names=cfg["classes"],
        options=options,
        backup_root=paths.label_backup_root,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Video -> SAM2 -> YOLOv8 -> ONNX pipeline")
    parser.add_argument("--task", default=None, help="任务名，对应 Src/tasks/<task>/")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for c in [
        "prompt_gui",
        "yolo_review_gui",
        "extract_frames",
        "sam2_label",
        "mask_to_yolo",
        "train_yolov8",
        "export_onnx",
        "run_all",
    ]:
        sub.add_parser(c)
    init_parser = sub.add_parser("init_task")
    init_parser.add_argument("--task", required=True, help="要创建的任务名")
    init_parser.add_argument("--classes", nargs="+", required=True, help="任务类别列表")
    clear_parser = sub.add_parser("clear_yolo_labels")
    clear_parser.add_argument("--all", action="store_true", help="删除全部YOLO标注")
    clear_parser.add_argument("--class-id", type=int, default=None, help="只删除指定class id的标注")
    clear_parser.add_argument("--class-name", default=None, help="只删除指定类别名的标注")
    clear_parser.add_argument("--dry-run", action="store_true", help="只统计将删除的内容，不写入文件")
    clear_parser.add_argument("--no-backup", action="store_true", help="不备份原始label文件")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    if args.cmd == "init_task":
        paths = init_task_files(root, args.task, list(args.classes))
        print(f"created task config: {paths.task_config_file}")
        print(f"created task state: {paths.state_file}")
        print(f"asset dir: {paths.asset_root}")
        return

    task_id = args.task
    if not task_id:
        raise RuntimeError("除 init_task 外，其他命令都必须传 --task")

    paths, cfg, state_cfg = load_task_bundle(root, task_id)
    cfg["_task_paths"] = paths
    cfg["_state_path"] = paths.state_file
    cfg = sync_task_videos(cfg, state_cfg, paths.state_file)

    handlers = {
        "extract_frames": cmd_extract_frames,
        "sam2_label": cmd_sam2_label,
        "mask_to_yolo": cmd_mask_to_yolo,
        "train_yolov8": cmd_train,
        "export_onnx": cmd_export,
    }

    outputs: dict[str, Any] = {}
    if args.cmd == "prompt_gui":
        out = cmd_prompt_gui(cfg)
        outputs[args.cmd] = out
    elif args.cmd == "yolo_review_gui":
        out = cmd_yolo_review_gui(cfg)
        outputs[args.cmd] = out
    elif args.cmd == "clear_yolo_labels":
        out = cmd_clear_yolo_labels(cfg, args)
        outputs[args.cmd] = out
    elif args.cmd == "run_all":
        for stage in ["extract_frames", "sam2_label", "mask_to_yolo", "train_yolov8", "export_onnx"]:
            out = handlers[stage](cfg)
            outputs[stage] = out
            print(f"[{stage}] done")
    else:
        out = handlers[args.cmd](cfg)
        outputs[args.cmd] = out

    report_file = paths.report_file
    ensure_dir(report_file.parent)
    dump_json(report_file, outputs)
    print(f"report: {report_file}")


if __name__ == "__main__":
    main()
