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

    model_name = train_cfg.get("model", "yolov8n.pt")
    epochs = int(train_cfg.get("epochs", 50))
    imgsz = int(train_cfg.get("imgsz", 640))
    batch = int(train_cfg.get("batch", 16))
    device = resolve_device(train_cfg.get("device", "cpu"))
    project = str(runs_dir)
    name = train_cfg.get("name", "train_task1")

    model = YOLO(model_name)
    result = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        exist_ok=True,
    )

    save_dir = Path(result.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    return {
        "save_dir": str(save_dir),
        "best_pt": str(best_pt),
        "exists_best": best_pt.exists(),
        "device": device,
    }
