from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class ClearYoloLabelsOptions:
    all_labels: bool = False
    class_id: int | None = None
    class_name: str | None = None
    dry_run: bool = False
    backup: bool = True


def _iter_label_files(yolo_root: Path) -> list[Path]:
    labels_root = yolo_root / "labels"
    if not labels_root.exists():
        raise RuntimeError(f"未发现YOLO labels目录: {labels_root}")
    return sorted(labels_root.glob("*/*.txt"))


def _resolve_target_class_ids(class_names: list[str], options: ClearYoloLabelsOptions) -> set[int]:
    target_ids: set[int] = set()
    if options.class_id is not None:
        if options.class_id < 0 or options.class_id >= len(class_names):
            raise RuntimeError(f"class_id 超出范围: {options.class_id}")
        target_ids.add(options.class_id)

    if options.class_name is not None:
        if options.class_name not in class_names:
            raise RuntimeError(f"未知类别: {options.class_name}，可选: {', '.join(class_names)}")
        target_ids.add(class_names.index(options.class_name))

    return target_ids


def clear_yolo_labels(
    yolo_root: Path,
    class_names: list[str],
    options: ClearYoloLabelsOptions,
    backup_root: Path,
) -> dict[str, Any]:
    target_class_ids = _resolve_target_class_ids(class_names, options)
    if not options.all_labels and not target_class_ids:
        raise RuntimeError("请指定 --all、--class-id 或 --class-name")
    if options.all_labels and target_class_ids:
        raise RuntimeError("--all 不能和 --class-id/--class-name 同时使用")

    label_files = _iter_label_files(yolo_root)
    backup_dir: Path | None = None
    if options.backup and not options.dry_run:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = backup_root / stamp

    total_labels = 0
    removed_labels = 0
    changed_files = 0
    empty_files_after = 0
    invalid_lines = 0
    class_counts_removed = {name: 0 for name in class_names}

    for label_file in label_files:
        original = label_file.read_text(encoding="utf-8")
        kept_lines: list[str] = []
        file_removed = 0

        for raw_line in original.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            try:
                class_id = int(float(parts[0]))
            except (IndexError, ValueError):
                invalid_lines += 1
                kept_lines.append(line)
                continue

            total_labels += 1
            should_remove = options.all_labels or class_id in target_class_ids
            if should_remove:
                removed_labels += 1
                file_removed += 1
                if 0 <= class_id < len(class_names):
                    class_counts_removed[class_names[class_id]] += 1
            else:
                kept_lines.append(line)

        if file_removed == 0:
            continue

        changed_files += 1
        if not kept_lines:
            empty_files_after += 1

        if options.dry_run:
            continue

        if backup_dir is not None:
            rel_path = label_file.relative_to(yolo_root)
            backup_path = backup_dir / rel_path
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(label_file, backup_path)

        new_text = "\n".join(kept_lines)
        if new_text:
            new_text += "\n"
        label_file.write_text(new_text, encoding="utf-8")

    class_counts_removed = {k: v for k, v in class_counts_removed.items() if v > 0}
    return {
        "dataset_root": str(yolo_root),
        "mode": "all" if options.all_labels else "class",
        "dry_run": options.dry_run,
        "backup_dir": str(backup_dir) if backup_dir is not None else None,
        "total_label_files": len(label_files),
        "changed_files": changed_files,
        "empty_files_after": empty_files_after,
        "total_labels_before": total_labels,
        "removed_labels": removed_labels,
        "remaining_labels_estimate": total_labels - removed_labels,
        "removed_by_class": class_counts_removed,
        "invalid_lines_kept": invalid_lines,
    }
