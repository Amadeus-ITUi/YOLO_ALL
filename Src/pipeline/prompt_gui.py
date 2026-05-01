from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from .task_paths import resolve_task_video_path, task_paths_from_config
from .utils import dump_yaml, load_yaml


@dataclass
class BoxAnn:
    instance_id: int
    class_id: int
    frame_index: int
    x1: int
    y1: int
    x2: int
    y2: int


class PromptGUI:
    def __init__(self, config_path: Path):
        self.config_path = config_path
        self.cfg = load_yaml(config_path)
        self.root = config_path.parent.parent
        self.paths = task_paths_from_config({**self.cfg, "_root": self.root})

        self.classes: list[str] = list(self.cfg.get("classes", []))
        if not self.classes:
            raise RuntimeError("config.yaml 缺少 classes")

        self.videos: list[dict[str, Any]] = list(self.cfg.get("videos", []))
        if not self.videos:
            raise RuntimeError("config.yaml 缺少 videos")

        self.current_video_idx = 0
        self.current_frame_idx = 0
        self.current_class_id = 0
        self.annotations: dict[str, list[BoxAnn]] = {}

        self.dragging = False
        self.start_pt: tuple[int, int] | None = None
        self.end_pt: tuple[int, int] | None = None

        self.window_name = "Prompt GUI"
        self.cap: cv2.VideoCapture | None = None
        self.total_frames = 0

        self._load_existing_annotations()

    def _load_existing_annotations(self) -> None:
        max_instance = 0
        for v in self.videos:
            vid = v["video_id"]
            ann = []
            for p in v.get("prompts", []):
                if p.get("kind") != "box":
                    continue
                box = p.get("box")
                if not box or len(box) != 4:
                    continue
                inst = int(p["instance_id"])
                max_instance = max(max_instance, inst)
                ann.append(
                    BoxAnn(
                        instance_id=inst,
                        class_id=int(p["class_id"]),
                        frame_index=int(p.get("frame_index", 0)),
                        x1=int(box[0]),
                        y1=int(box[1]),
                        x2=int(box[2]),
                        y2=int(box[3]),
                    )
                )
            self.annotations[vid] = ann
        self.next_instance_id = max_instance + 1 if max_instance > 0 else 1

    def _open_current_video(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        v = self.videos[self.current_video_idx]
        video_path = resolve_task_video_path(self.paths, v["video_file"])
        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开视频: {video_path}")
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.current_frame_idx = 0

    def _read_frame(self, frame_idx: int):
        if self.cap is None:
            return None
        frame_idx = max(0, min(frame_idx, max(0, self.total_frames - 1)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.current_frame_idx = frame_idx
        return frame

    def _anns_of_current_frame(self) -> list[BoxAnn]:
        vid = self.videos[self.current_video_idx]["video_id"]
        anns = self.annotations.get(vid, [])
        return [a for a in anns if a.frame_index == self.current_frame_idx]

    def _draw_overlay(self, frame):
        anns = self._anns_of_current_frame()
        for a in anns:
            color = self._color_of_class(a.class_id)
            cv2.rectangle(frame, (a.x1, a.y1), (a.x2, a.y2), color, 2)
            text = f"i{a.instance_id} c{a.class_id}:{self.classes[a.class_id]}"
            cv2.putText(frame, text, (a.x1, max(20, a.y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        if self.dragging and self.start_pt and self.end_pt:
            cv2.rectangle(frame, self.start_pt, self.end_pt, (255, 255, 255), 1)

        v = self.videos[self.current_video_idx]
        vid = v["video_id"]
        total_anns = len(self.annotations.get(vid, []))
        info1 = f"Video[{self.current_video_idx+1}/{len(self.videos)}]={vid} Frame={self.current_frame_idx}/{max(0, self.total_frames-1)}"
        info2 = f"Class={self.current_class_id}:{self.classes[self.current_class_id]}  TotalAnns={total_anns}"
        info3 = "Keys: a/d prev/next frame | w/s prev/next video | [/] class | drag=box | u undo frame | x clear frame | S save | q quit"
        cv2.putText(frame, info1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, info2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, info3, (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 1, cv2.LINE_AA)

    @staticmethod
    def _color_of_class(class_id: int) -> tuple[int, int, int]:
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

    def _on_mouse(self, event, x, y, flags, param):
        _ = flags
        _ = param
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
            self.start_pt = (x, y)
            self.end_pt = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.end_pt = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.dragging:
            self.dragging = False
            self.end_pt = (x, y)
            self._commit_box()

    def _commit_box(self) -> None:
        if not self.start_pt or not self.end_pt:
            return
        x1, y1 = self.start_pt
        x2, y2 = self.end_pt
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if (x2 - x1) < 3 or (y2 - y1) < 3:
            return

        vid = self.videos[self.current_video_idx]["video_id"]
        ann = BoxAnn(
            instance_id=self.next_instance_id,
            class_id=self.current_class_id,
            frame_index=self.current_frame_idx,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
        )
        self.annotations.setdefault(vid, []).append(ann)
        self.next_instance_id += 1

    def _undo_last_of_frame(self) -> None:
        vid = self.videos[self.current_video_idx]["video_id"]
        anns = self.annotations.get(vid, [])
        for i in range(len(anns) - 1, -1, -1):
            if anns[i].frame_index == self.current_frame_idx:
                anns.pop(i)
                return

    def _clear_current_frame(self) -> None:
        vid = self.videos[self.current_video_idx]["video_id"]
        anns = self.annotations.get(vid, [])
        self.annotations[vid] = [a for a in anns if a.frame_index != self.current_frame_idx]

    def _persist(self) -> None:
        videos_out = []
        for v in self.videos:
            vid = v["video_id"]
            out_v = dict(v)
            prompts = []
            for a in sorted(self.annotations.get(vid, []), key=lambda z: (z.frame_index, z.instance_id)):
                prompts.append(
                    {
                        "instance_id": int(a.instance_id),
                        "class_id": int(a.class_id),
                        "kind": "box",
                        "frame_index": int(a.frame_index),
                        "box": [int(a.x1), int(a.y1), int(a.x2), int(a.y2)],
                    }
                )
            out_v["prompts"] = prompts
            videos_out.append(out_v)

        out_cfg = dict(self.cfg)
        out_cfg["videos"] = videos_out
        dump_yaml(self.config_path, out_cfg)

    def run(self) -> dict[str, Any]:
        self._open_current_video()
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self._on_mouse)

        while True:
            frame = self._read_frame(self.current_frame_idx)
            if frame is None:
                break
            self._draw_overlay(frame)
            cv2.imshow(self.window_name, frame)

            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                continue

            if key == ord("q"):
                break
            if key == ord("d"):
                self.current_frame_idx = min(self.current_frame_idx + 1, max(0, self.total_frames - 1))
            elif key == ord("a"):
                self.current_frame_idx = max(self.current_frame_idx - 1, 0)
            elif key == ord("w"):
                self.current_video_idx = max(self.current_video_idx - 1, 0)
                self._open_current_video()
            elif key == ord("s"):
                self.current_video_idx = min(self.current_video_idx + 1, len(self.videos) - 1)
                self._open_current_video()
            elif key == ord("]"):
                self.current_class_id = (self.current_class_id + 1) % len(self.classes)
            elif key == ord("["):
                self.current_class_id = (self.current_class_id - 1) % len(self.classes)
            elif key == ord("u"):
                self._undo_last_of_frame()
            elif key == ord("x"):
                self._clear_current_frame()
            elif key == ord("S"):
                self._persist()
                break

        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()

        # 无论是否按S，都保存一次，避免误丢。
        self._persist()

        total = 0
        per_video = {}
        for v in self.videos:
            vid = v["video_id"]
            n = len(self.annotations.get(vid, []))
            per_video[vid] = n
            total += n
        return {
            "config": str(self.config_path),
            "total_prompts": total,
            "per_video_prompts": per_video,
        }


def run_prompt_gui(config_path: Path) -> dict[str, Any]:
    gui = PromptGUI(config_path)
    return gui.run()
