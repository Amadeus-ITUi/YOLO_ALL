from __future__ import annotations

from dataclasses import dataclass
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .utils import dump_json, ensure_dir, list_images_sorted


@dataclass
class Prompt:
    instance_id: int
    class_id: int
    kind: str
    frame_index: int
    points: list[list[float]] | None = None
    point_labels: list[int] | None = None
    box: list[float] | None = None


class SAM2VideoAdapter:
    """SAM2 预测器适配层。

    这里封装两种模式：
    1) 真正的 SAM2（当环境中可导入并配置好权重）
    2) 保底模式：用首帧框在后续帧直接复用（仅用于端到端联调）
    """

    def __init__(self, sam2_cfg: dict[str, Any]):
        self.sam2_cfg = sam2_cfg
        self.impl = sam2_cfg.get("impl", "fallback")
        self.model = None
        self.device = self._resolve_device(sam2_cfg.get("device", "auto"))

        if self.impl == "sam2":
            try:
                # 运行时按常见API尝试导入，避免硬编码锁死。
                from sam2.build_sam import build_sam2_video_predictor  # type: ignore

                model_cfg = sam2_cfg["model_cfg"]
                checkpoint = sam2_cfg["checkpoint"]
                self.model = build_sam2_video_predictor(model_cfg, checkpoint, device=self.device)
            except Exception as e:
                raise RuntimeError(
                    "SAM2初始化失败。请检查sam2安装、checkpoint与model_cfg配置。"
                ) from e

    @staticmethod
    def _resolve_device(device_cfg: Any) -> str:
        if device_cfg is None:
            return "cpu"
        value = str(device_cfg).strip().lower()
        if value in {"cpu", "-1"}:
            return "cpu"
        if value == "auto":
            try:
                import torch

                return "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                return "cpu"
        return str(device_cfg)

    def run_video(self, frames_dir: Path, prompts: list[Prompt], drift_reset_interval: int) -> dict[int, dict[int, np.ndarray]]:
        images = list_images_sorted(frames_dir)
        if not images:
            raise RuntimeError(f"未发现帧图片: {frames_dir}")

        if self.impl == "fallback":
            return self._run_fallback(images, prompts)
        return self._run_sam2(images, prompts, drift_reset_interval)

    def _run_fallback(self, images: list[Path], prompts: list[Prompt]) -> dict[int, dict[int, np.ndarray]]:
        first = cv2.imread(str(images[0]))
        h, w = first.shape[:2]

        masks_by_frame: dict[int, dict[int, np.ndarray]] = {}
        seed_masks: dict[int, np.ndarray] = {}

        for p in prompts:
            if p.kind != "box" or not p.box:
                continue
            x1, y1, x2, y2 = [int(v) for v in p.box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            m = np.zeros((h, w), dtype=np.uint8)
            m[y1 : y2 + 1, x1 : x2 + 1] = 1
            seed_masks[p.instance_id] = m

        for fi in range(len(images)):
            masks_by_frame[fi] = {iid: m.copy() for iid, m in seed_masks.items()}
        return masks_by_frame

    def _run_sam2(
        self,
        images: list[Path],
        prompts: list[Prompt],
        drift_reset_interval: int,
    ) -> dict[int, dict[int, np.ndarray]]:
        import torch

        predictor = self.model
        inference_ctx = torch.inference_mode()
        if self.device.startswith("cuda"):
            autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        else:
            autocast_ctx = nullcontext()

        with inference_ctx, autocast_ctx:
            state = predictor.init_state(video_path=str(images[0].parent))

            for p in prompts:
                if p.kind == "box" and p.box:
                    predictor.add_new_points_or_box(
                        inference_state=state,
                        frame_idx=p.frame_index,
                        obj_id=p.instance_id,
                        box=np.array(p.box, dtype=np.float32),
                    )
                elif p.kind == "points" and p.points and p.point_labels:
                    predictor.add_new_points_or_box(
                        inference_state=state,
                        frame_idx=p.frame_index,
                        obj_id=p.instance_id,
                        points=np.array(p.points, dtype=np.float32),
                        labels=np.array(p.point_labels, dtype=np.int32),
                    )

            # 预留复位能力：后续可在关键帧继续add_new_points_or_box。
            _ = drift_reset_interval

            masks_by_frame: dict[int, dict[int, np.ndarray]] = {}
            for frame_idx, obj_ids, mask_logits in predictor.propagate_in_video(state):
                frame_map: dict[int, np.ndarray] = {}
                for j, obj_id in enumerate(obj_ids):
                    mask = (mask_logits[j] > 0.0).detach().cpu().numpy().astype(np.uint8)
                    if mask.ndim == 3:
                        mask = mask[0]
                    frame_map[int(obj_id)] = mask
                masks_by_frame[int(frame_idx)] = frame_map
        return masks_by_frame


def run_sam2_labeling(
    frames_root: Path,
    out_root: Path,
    class_names: list[str],
    videos_cfg: list[dict[str, Any]],
    sam2_cfg: dict[str, Any],
    drift_reset_interval: int,
    skip_existing: bool = True,
) -> dict[str, Any]:
    ensure_dir(out_root)
    summary: dict[str, Any] = {}

    for v in videos_cfg:
        video_id = v["video_id"]
        prompts = [Prompt(**p) for p in v.get("prompts", [])]
        frame_dir = frames_root / video_id
        video_out = ensure_dir(out_root / video_id)
        meta_path = video_out / "annotations.json"

        if skip_existing and meta_path.exists():
            frame_files = list_images_sorted(frame_dir)
            summary[video_id] = {
                "total_frames": len(frame_files),
                "instances": [],
                "labels_written": 0,
                "skipped": True,
                "skip_reason": "SAM2 annotations already exist",
                "annotation_file": str(meta_path),
            }
            continue

        adapter = SAM2VideoAdapter(sam2_cfg)
        masks_by_frame = adapter.run_video(frame_dir, prompts, drift_reset_interval)

        # 保存每帧每实例mask为PNG，并输出meta
        frame_files = list_images_sorted(frame_dir)
        id2class = {p.instance_id: p.class_id for p in prompts}
        records = []

        for frame_idx, img_path in enumerate(frame_files):
            instance_masks = masks_by_frame.get(frame_idx, {})
            for instance_id, mask in instance_masks.items():
                class_id = id2class.get(instance_id, -1)
                if class_id < 0:
                    continue
                class_name = class_names[class_id]
                mask_dir = ensure_dir(video_out / "masks" / class_name)
                mask_path = mask_dir / f"{frame_idx:06d}_inst{instance_id}.png"
                cv2.imwrite(str(mask_path), (mask * 255).astype(np.uint8))
                records.append(
                    {
                        "frame_index": frame_idx,
                        "frame_file": str(img_path),
                        "instance_id": instance_id,
                        "class_id": class_id,
                        "class_name": class_name,
                        "mask_file": str(mask_path),
                    }
                )

        meta = {
            "video_id": video_id,
            "total_frames": len(frame_files),
            "records": records,
        }
        dump_json(meta_path, meta)
        summary[video_id] = {
            "total_frames": len(frame_files),
            "instances": sorted(list({r["instance_id"] for r in records})),
            "labels_written": len(records),
            "skipped": False,
        }

    return summary
