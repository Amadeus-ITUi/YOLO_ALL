from __future__ import annotations

from pathlib import Path
from typing import Any


def resolve_device(device_cfg: Any) -> str:
    """将配置设备值转换为ultralytics可识别设备。"""
    if device_cfg is None:
        return "cpu"

    value = str(device_cfg).strip().lower()
    if value in {"cpu", "-1"}:
        return "cpu"

    if value == "auto":
        try:
            import torch

            return "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    return str(device_cfg)


def train_yolov8(data_yaml: Path, runs_dir: Path, train_cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise RuntimeError("未安装 ultralytics，请先安装requirements") from e

    train_mode = str(train_cfg.get("train_mode", "fresh")).strip().lower()
    model_name = train_cfg.get("model", "yolov8n.pt")
    epochs = int(train_cfg.get("epochs", 50))
    imgsz = int(train_cfg.get("imgsz", 640))
    batch = int(train_cfg.get("batch", 16))
    workers = int(train_cfg.get("workers", 2))
    device = resolve_device(train_cfg.get("device", "cpu"))
    project = str(runs_dir)
    name = train_cfg.get("name", "train_task1")

    if train_mode == "resume":
        resume_from = Path(train_cfg.get("resume_from") or runs_dir / name / "weights" / "last.pt")
        if not resume_from.exists():
            raise RuntimeError(f"resume checkpoint 不存在: {resume_from}")
        model = YOLO(str(resume_from))
        result = model.train(resume=True, device=device, workers=workers)
        model_source = str(resume_from)
    elif train_mode in {"fresh", "finetune"}:
        model = YOLO(model_name)
        result = model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            workers=workers,
            project=project,
            name=name,
            exist_ok=True,
        )
        model_source = str(model_name)
    else:
        raise RuntimeError("train_mode 只能是 fresh、finetune 或 resume")

    save_dir = Path(result.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    return {
        "train_mode": train_mode,
        "model_source": model_source,
        "data_yaml": str(data_yaml),
        "save_dir": str(save_dir),
        "best_pt": str(best_pt),
        "exists_best": best_pt.exists(),
        "device": device,
        "workers": workers,
    }
