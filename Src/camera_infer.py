from __future__ import annotations

import argparse
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


# ===================== 直接在这里改默认配置 =====================
# 命令行参数会覆盖这里的值；不传命令行时就使用这里的配置。
DEFAULT_CONFIG = {
    "model": "Runs/task_1/train_task1/weights/best.pt",  # 模型路径，支持 .pt 或 .onnx。
    "mode": "auto",  # auto / yolo / onnx。auto 按模型后缀自动判断。
    "data": "Dataset/task_1/yolo/data.yaml",  # YOLO data.yaml，用于读取类别名。
    "device": "/dev/video2",  # 摄像头设备节点。多相机时改成 /dev/video0、/dev/video1。
    "width": 1920,  # 画面宽度。越大越清晰，但占用更高。
    "height": 1080,  # 画面高度。需填设备支持的组合。
    "fps": 30.0,  # 摄像头帧率。
    "pixel_format": "MJPG",  # 像素格式：MJPG 常见高帧率；YUYV 画质稳定但带宽高。
    "imgsz": 640,  # 推理输入尺寸。
    "conf": 0.6,  # 置信度阈值。
    "iou": 0.45,  # NMS IoU阈值。
    "show_fps": 1,  # 是否在画面左上角显示FPS。
    # User Controls
    "brightness": 0,
    "contrast": 32,
    "saturation": 64,
    "hue": 0,
    "white_balance_automatic": 1,
    "gamma": 100,
    "gain": 0,
    "power_line_frequency": 2,
    "white_balance_temperature": 4600,
    "sharpness": 3,
    "backlight_compensation": 1,
    # Camera Controls
    "auto_exposure": 3,
    "exposure_time_absolute": 157,
    "exposure_dynamic_framerate": 1,
    "pan_absolute": 0,
    "tilt_absolute": 0,
    "focus_absolute": 170,
    "focus_automatic_continuous": 1,
    "zoom_absolute": 0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用摄像头运行 YOLO .pt 或 ONNX 模型。")
    parser.add_argument("--model", default=None, help="模型路径，支持 .pt 或 .onnx")
    parser.add_argument("--mode", choices=["auto", "yolo", "onnx"], default=None)
    parser.add_argument("--data", default=None, help="YOLO data.yaml，用于读取类别名")
    parser.add_argument("--device", default=None, help="摄像头设备路径，如 /dev/video2")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--pixel-format", default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=None)
    parser.add_argument("--show-fps", type=int, choices=[0, 1], default=None)

    # User Controls
    parser.add_argument("--brightness", type=int, default=None)
    parser.add_argument("--contrast", type=int, default=None)
    parser.add_argument("--saturation", type=int, default=None)
    parser.add_argument("--hue", type=int, default=None)
    parser.add_argument("--white-balance-automatic", type=int, choices=[0, 1], default=None)
    parser.add_argument("--gamma", type=int, default=None)
    parser.add_argument("--gain", type=int, default=None)
    parser.add_argument("--power-line-frequency", type=int, choices=[0, 1, 2], default=None)
    parser.add_argument("--white-balance-temperature", type=int, default=None)
    parser.add_argument("--sharpness", type=int, default=None)
    parser.add_argument("--backlight-compensation", type=int, default=None)

    # Camera Controls
    parser.add_argument("--auto-exposure", type=int, choices=[1, 3], default=None)
    parser.add_argument("--exposure-time-absolute", type=int, default=None)
    parser.add_argument("--exposure-dynamic-framerate", type=int, choices=[0, 1], default=None)
    parser.add_argument("--pan-absolute", type=int, default=None)
    parser.add_argument("--tilt-absolute", type=int, default=None)
    parser.add_argument("--focus-absolute", type=int, default=None)
    parser.add_argument("--focus-automatic-continuous", type=int, choices=[0, 1], default=None)
    parser.add_argument("--zoom-absolute", type=int, default=None)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg = DEFAULT_CONFIG.copy()
    for key in cfg:
        cli_value = getattr(args, key, None)
        if cli_value is not None:
            cfg[key] = cli_value
    return cfg


def video_index_from_device(device: str):
    match = re.fullmatch(r"/dev/video(\d+)", str(device).strip())
    if match:
        return int(match.group(1))
    return device


def set_v4l2_control(device: str, name: str, value: int) -> None:
    cmd = ["v4l2-ctl", "-d", device, "-c", f"{name}={value}"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[WARN] 设置 {name}={value} 失败: {result.stderr.strip()}")
    else:
        print(f"[OK] {name}={value}")


def set_v4l2_format(device: str, width, height, pixel_format) -> None:
    if width is None and height is None and pixel_format is None:
        return

    fields = []
    if width is not None:
        fields.append(f"width={width}")
    if height is not None:
        fields.append(f"height={height}")
    if pixel_format is not None:
        fields.append(f"pixelformat={pixel_format}")

    cmd = ["v4l2-ctl", "-d", device, "--set-fmt-video=" + ",".join(fields)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[WARN] 设置视频格式失败: {result.stderr.strip()}")
    else:
        print(f"[OK] 视频格式: {','.join(fields)}")


def set_v4l2_fps(device: str, fps: float) -> None:
    cmd = ["v4l2-ctl", "-d", device, f"--set-parm={fps}"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[WARN] 设置 FPS={fps} 失败: {result.stderr.strip()}")
    else:
        print(f"[OK] FPS={fps}")


def configure_camera(cfg: dict[str, Any]) -> None:
    set_v4l2_format(cfg["device"], cfg["width"], cfg["height"], cfg["pixel_format"])
    if cfg["fps"] is not None:
        set_v4l2_fps(cfg["device"], cfg["fps"])

    if cfg["white_balance_automatic"] is not None:
        set_v4l2_control(cfg["device"], "white_balance_automatic", cfg["white_balance_automatic"])
    if cfg["auto_exposure"] is not None:
        set_v4l2_control(cfg["device"], "auto_exposure", cfg["auto_exposure"])
    if cfg["focus_automatic_continuous"] is not None:
        set_v4l2_control(cfg["device"], "focus_automatic_continuous", cfg["focus_automatic_continuous"])

    controls = {
        "brightness": cfg["brightness"],
        "contrast": cfg["contrast"],
        "saturation": cfg["saturation"],
        "hue": cfg["hue"],
        "gamma": cfg["gamma"],
        "gain": cfg["gain"],
        "power_line_frequency": cfg["power_line_frequency"],
        "white_balance_temperature": cfg["white_balance_temperature"],
        "sharpness": cfg["sharpness"],
        "backlight_compensation": cfg["backlight_compensation"],
        "exposure_time_absolute": cfg["exposure_time_absolute"],
        "exposure_dynamic_framerate": cfg["exposure_dynamic_framerate"],
        "pan_absolute": cfg["pan_absolute"],
        "tilt_absolute": cfg["tilt_absolute"],
        "focus_absolute": cfg["focus_absolute"],
        "zoom_absolute": cfg["zoom_absolute"],
    }
    for name, value in controls.items():
        if value is not None:
            set_v4l2_control(cfg["device"], name, value)


def resolve_model_path(model_path: str) -> Path:
    path = Path(model_path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        raise FileNotFoundError(f"模型文件不存在: {path}")
    return path


def resolve_mode(model_path: Path, mode: str) -> str:
    suffix = model_path.suffix.lower()
    if mode == "onnx" and suffix != ".onnx":
        raise RuntimeError(f"--mode onnx 需要 .onnx 模型文件，当前是: {model_path}")
    if mode == "yolo" and suffix == ".onnx":
        raise RuntimeError(f"--mode yolo 需要 .pt 模型文件，当前是: {model_path}")
    if mode != "auto":
        return mode
    if suffix == ".onnx":
        return "onnx"
    return "yolo"


def load_class_names(data_yaml: str | None, fallback_names: dict[int, str] | None = None) -> dict[int, str]:
    if fallback_names:
        return {int(k): str(v) for k, v in fallback_names.items()}
    if not data_yaml:
        return {}

    path = Path(data_yaml).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    names = data.get("names", {})
    if isinstance(names, list):
        return {i: str(name) for i, name in enumerate(names)}
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {}


def color_for_class(class_id: int) -> tuple[int, int, int]:
    palette = [
        (0, 255, 0),
        (0, 200, 255),
        (255, 180, 0),
        (255, 0, 180),
        (180, 255, 0),
        (0, 180, 255),
        (255, 0, 0),
        (0, 0, 255),
    ]
    return palette[class_id % len(palette)]


def draw_detections(frame, detections: list[tuple[int, float, tuple[int, int, int, int]]], names: dict[int, str]) -> None:
    for class_id, conf, (x1, y1, x2, y2) in detections:
        color = color_for_class(class_id)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{names.get(class_id, str(class_id))} {conf:.2f}"
        cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


class YoloPtDetector:
    def __init__(self, model_path: Path, cfg: dict[str, Any]):
        from ultralytics import YOLO

        self.model = YOLO(str(model_path))
        self.cfg = cfg
        self.names = load_class_names(cfg["data"], getattr(self.model, "names", None))

    def infer(self, frame) -> list[tuple[int, float, tuple[int, int, int, int]]]:
        results = self.model.predict(
            source=frame,
            imgsz=int(self.cfg["imgsz"]),
            conf=float(self.cfg["conf"]),
            iou=float(self.cfg["iou"]),
            verbose=False,
        )
        detections: list[tuple[int, float, tuple[int, int, int, int]]] = []
        if not results:
            return detections
        result = results[0]
        if result.boxes is None:
            return detections
        for box in result.boxes:
            xyxy = box.xyxy[0].detach().cpu().numpy()
            class_id = int(box.cls[0].detach().cpu().item())
            conf = float(box.conf[0].detach().cpu().item())
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            detections.append((class_id, conf, (x1, y1, x2, y2)))
        return detections


class OnnxDetector:
    def __init__(self, model_path: Path, cfg: dict[str, Any]):
        import onnxruntime as ort

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        available = ort.get_available_providers()
        providers = [p for p in providers if p in available]
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [out.name for out in self.session.get_outputs()]
        self.cfg = cfg
        self.names = load_class_names(cfg["data"])

    @staticmethod
    def _letterbox(frame, imgsz: int):
        h, w = frame.shape[:2]
        ratio = min(imgsz / w, imgsz / h)
        new_w = int(round(w * ratio))
        new_h = int(round(h * ratio))
        pad_w = imgsz - new_w
        pad_h = imgsz - new_h
        left = pad_w // 2
        top = pad_h // 2
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        canvas[top : top + new_h, left : left + new_w] = resized
        return canvas, ratio, left, top

    @staticmethod
    def _nms(detections: list[tuple[int, float, tuple[int, int, int, int]]], iou_threshold: float):
        if not detections:
            return []
        boxes = [[x1, y1, x2 - x1 + 1, y2 - y1 + 1] for _, _, (x1, y1, x2, y2) in detections]
        scores = [conf for _, conf, _ in detections]
        indices = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=0.0, nms_threshold=iou_threshold)
        if len(indices) == 0:
            return []
        flat_indices = np.array(indices).reshape(-1).tolist()
        return [detections[i] for i in flat_indices]

    def infer(self, frame) -> list[tuple[int, float, tuple[int, int, int, int]]]:
        imgsz = int(self.cfg["imgsz"])
        conf_threshold = float(self.cfg["conf"])
        iou_threshold = float(self.cfg["iou"])
        h, w = frame.shape[:2]
        image, ratio, pad_x, pad_y = self._letterbox(frame, imgsz)
        blob = image[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        outputs = self.session.run(self.output_names, {self.input_name: blob})
        pred = np.squeeze(outputs[0])
        if pred.ndim != 2:
            return []
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T

        detections: list[tuple[int, float, tuple[int, int, int, int]]] = []
        for row in pred:
            if row.shape[0] < 5:
                continue
            scores = row[4:]
            class_id = int(np.argmax(scores))
            conf = float(scores[class_id])
            if conf < conf_threshold:
                continue

            cx, cy, bw, bh = [float(v) for v in row[:4]]
            x1 = int(round((cx - bw / 2.0 - pad_x) / ratio))
            y1 = int(round((cy - bh / 2.0 - pad_y) / ratio))
            x2 = int(round((cx + bw / 2.0 - pad_x) / ratio))
            y2 = int(round((cy + bh / 2.0 - pad_y) / ratio))
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append((class_id, conf, (x1, y1, x2, y2)))

        return self._nms(detections, iou_threshold)


def build_detector(model_path: Path, cfg: dict[str, Any]):
    mode = resolve_mode(model_path, str(cfg["mode"]))
    if mode == "onnx":
        return OnnxDetector(model_path, cfg), mode
    return YoloPtDetector(model_path, cfg), mode


def main() -> None:
    cfg = build_config(parse_args())
    try:
        model_path = resolve_model_path(str(cfg["model"]))
        detector, mode = build_detector(model_path, cfg)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"错误: {e}")
        return

    configure_camera(cfg)
    cap = cv2.VideoCapture(video_index_from_device(cfg["device"]), cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"无法打开摄像头: {cfg['device']}")
        return

    print(f"模型已加载: {model_path}")
    print(f"推理模式: {mode}")
    print("摄像头已打开，按 q 键退出。")

    last_time = time.perf_counter()
    fps = 0.0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("读取画面失败，正在退出。")
            break

        detections = detector.infer(frame)
        draw_detections(frame, detections, detector.names)

        now = time.perf_counter()
        dt = max(now - last_time, 1e-6)
        last_time = now
        fps = fps * 0.9 + (1.0 / dt) * 0.1 if fps > 0 else 1.0 / dt
        if int(cfg["show_fps"]):
            cv2.putText(frame, f"FPS {fps:.1f}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("YOLO Camera Inference", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
