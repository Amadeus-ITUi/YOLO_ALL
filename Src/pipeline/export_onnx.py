from __future__ import annotations

from pathlib import Path
from typing import Any


def export_to_onnx(weight_path: Path, export_cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise RuntimeError("未安装 ultralytics，请先安装requirements") from e

    model = YOLO(str(weight_path))
    imgsz = int(export_cfg.get("imgsz", 640))
    opset = int(export_cfg.get("opset", 12))
    dynamic = bool(export_cfg.get("dynamic", True))
    simplify = bool(export_cfg.get("simplify", True))

    out_file = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        dynamic=dynamic,
        simplify=simplify,
    )

    return {
        "onnx_path": str(Path(out_file).resolve()),
        "exists": Path(out_file).exists(),
    }
