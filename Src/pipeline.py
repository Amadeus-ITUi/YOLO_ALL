from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from pipeline.checks import assert_paths_exist
from pipeline.utils import dump_json, ensure_dir, load_yaml


def load_config(config_path: Path) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    root = config_path.parent.parent
    cfg["_root"] = root
    return cfg


def cmd_extract_frames(cfg: dict[str, Any]) -> dict[str, Any]:
    from pipeline.extract_frames import extract_video_frames

    root = Path(cfg["_root"])
    extract_cfg = cfg["extract_frames"]
    videos = cfg["videos"]

    raw_root = ensure_dir(root / extract_cfg["output_root"])
    summary = {}
    for v in videos:
        video_id = v["video_id"]
        video_file = root / v["video_file"]
        out_dir = raw_root / video_id
        info = extract_video_frames(
            video_path=video_file,
            out_dir=out_dir,
            fps=float(extract_cfg.get("fps", 4.0)),
            resize_width=extract_cfg.get("resize_width"),
            resize_height=extract_cfg.get("resize_height"),
            start_sec=float(v.get("start_sec", 0.0)),
            end_sec=v.get("end_sec"),
        )
        summary[video_id] = info
    return summary


def cmd_sam2_label(cfg: dict[str, Any]) -> dict[str, Any]:
    from pipeline.sam2_label import run_sam2_labeling

    root = Path(cfg["_root"])
    raw_frames_root = root / cfg["extract_frames"]["output_root"]
    ann_root = root / cfg["sam2_label"]["output_root"]
    class_names = cfg["classes"]

    assert_paths_exist([raw_frames_root])
    return run_sam2_labeling(
        frames_root=raw_frames_root,
        out_root=ann_root,
        class_names=class_names,
        videos_cfg=cfg["videos"],
        sam2_cfg=cfg["sam2_label"]["sam2"],
        drift_reset_interval=int(cfg["sam2_label"].get("drift_reset_interval", 0)),
    )


def cmd_mask_to_yolo(cfg: dict[str, Any]) -> dict[str, Any]:
    from pipeline.mask_to_yolo import build_yolo_dataset

    root = Path(cfg["_root"])
    raw_frames_root = root / cfg["extract_frames"]["output_root"]
    ann_root = root / cfg["sam2_label"]["output_root"]
    yolo_root = root / cfg["mask_to_yolo"]["output_root"]

    assert_paths_exist([raw_frames_root, ann_root])
    return build_yolo_dataset(
        raw_frames_root=raw_frames_root,
        ann_root=ann_root,
        yolo_root=yolo_root,
        class_names=cfg["classes"],
        min_area_ratio=float(cfg["mask_to_yolo"].get("min_area_ratio", 0.0005)),
        val_ratio=float(cfg["mask_to_yolo"].get("val_ratio", 0.2)),
    )


def cmd_train(cfg: dict[str, Any]) -> dict[str, Any]:
    from pipeline.train_yolov8 import train_yolov8

    root = Path(cfg["_root"])
    train_cfg = cfg["train_yolov8"]
    data_yaml_cfg = train_cfg.get("data_yaml")
    data_yaml = root / data_yaml_cfg if data_yaml_cfg else root / cfg["mask_to_yolo"]["output_root"] / "data.yaml"
    runs_dir = ensure_dir(root / cfg["train_yolov8"]["project_dir"])
    assert_paths_exist([data_yaml])
    return train_yolov8(data_yaml, runs_dir, train_cfg)


def cmd_export(cfg: dict[str, Any]) -> dict[str, Any]:
    from pipeline.export_onnx import export_to_onnx

    root = Path(cfg["_root"])
    weight = root / cfg["export_onnx"]["weight_path"]
    assert_paths_exist([weight])
    return export_to_onnx(weight, cfg["export_onnx"])


def cmd_prompt_gui(cfg: dict[str, Any], cfg_path: Path) -> dict[str, Any]:
    from pipeline.prompt_gui import run_prompt_gui

    _ = cfg
    return run_prompt_gui(cfg_path)


def cmd_yolo_review_gui(cfg: dict[str, Any], cfg_path: Path) -> dict[str, Any]:
    from pipeline.yolo_review_gui import run_yolo_review_gui

    _ = cfg
    return run_yolo_review_gui(cfg_path)


def cmd_clear_yolo_labels(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    from pipeline.yolo_label_tools import ClearYoloLabelsOptions, clear_yolo_labels

    root = Path(cfg["_root"])
    yolo_root = root / cfg["mask_to_yolo"]["output_root"]
    backup_root = root / "Runs" / "task_1" / "yolo_label_backups"
    options = ClearYoloLabelsOptions(
        all_labels=bool(args.all),
        class_id=args.class_id,
        class_name=args.class_name,
        dry_run=bool(args.dry_run),
        backup=not bool(args.no_backup),
    )
    return clear_yolo_labels(
        yolo_root=yolo_root,
        class_names=cfg["classes"],
        options=options,
        backup_root=backup_root,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Video -> SAM2 -> YOLOv8 -> ONNX pipeline")
    parser.add_argument("--config", default="Src/config.yaml", help="配置文件路径")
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
    clear_parser = sub.add_parser("clear_yolo_labels")
    clear_parser.add_argument("--all", action="store_true", help="删除全部YOLO标注")
    clear_parser.add_argument("--class-id", type=int, default=None, help="只删除指定class id的标注")
    clear_parser.add_argument("--class-name", default=None, help="只删除指定类别名的标注")
    clear_parser.add_argument("--dry-run", action="store_true", help="只统计将删除的内容，不写入文件")
    clear_parser.add_argument("--no-backup", action="store_true", help="不备份原始label文件")
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)

    handlers = {
        "extract_frames": cmd_extract_frames,
        "sam2_label": cmd_sam2_label,
        "mask_to_yolo": cmd_mask_to_yolo,
        "train_yolov8": cmd_train,
        "export_onnx": cmd_export,
    }

    outputs: dict[str, Any] = {}
    if args.cmd == "prompt_gui":
        out = cmd_prompt_gui(cfg, cfg_path)
        outputs[args.cmd] = out
    elif args.cmd == "yolo_review_gui":
        out = cmd_yolo_review_gui(cfg, cfg_path)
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

    report_dir = ensure_dir(Path(cfg["_root"]) / "Runs" / "task_1")
    report_file = report_dir / "pipeline_report.json"
    dump_json(report_file, outputs)
    print(f"report: {report_file}")


if __name__ == "__main__":
    main()
