"""Per-video annotation json: <output_dir>/<video_name>.json

Layout (schema_version 2), written with indent (short lists / boxes / RLE kept on one line):
{
  "schema_version": 2,
  "video": {"path", "name", "total_frames", "fps", "width", "height", "duration"},
  "task_description": str,
  "models": {"vlm": str, "sam2": str},
  "objects": [str],                       # (1)
  "task_relevant_objects": [str],         # (2)
  "keyframe_detections": {                # (3) VLM boxes, bbox_2d relative 0-1000, bbox_px pixels
      "frame_indices", "frame_names", "frame_timestamps",
      "objects": [{"label", "bbox_2d": [box|null per keyframe], "bbox_px": [...]}]},
  "robot_parts": [{"name", "type": "arm"|"end_effector"}],          # robot arms + grippers/hands
  "robot_keyframe_detections": {... same layout as keyframe_detections ...},
  "subtasks": [{"id", "description", "start_time", "end_time", "start_frame", "end_frame",
                "actions": [{"action", "target", "description", "start_time", ...}]}],   # (4)
  "actions": [{"subtask_id", "action", "target", ...}],                                   # (5)
  "sam2": {"frame_size", "total_frames", "bbox_format", "mask_format",
           "objects": {label: {"obj_id", "prompt_frames",
                               "bboxes": [box|null per frame],      # (6)
                               "masks": [rle|null per frame],       # (7)
                               "track": {"centroids", "areas", "visible_segments", ...}}},  # (8)
           "robot":   {part:  {... same as objects ...}}},
  "errors": {step: message}
}
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from src.constant import ANNOTATION_SCHEMA_VERSION
from src.utils.video import VideoMeta


def annotation_path(output_dir: str | Path, video_path: str | Path) -> Path:
    return Path(output_dir) / f"{Path(video_path).stem}.json"


def new_annotation(meta: VideoMeta, task_description: str) -> dict:
    return {
        "schema_version": ANNOTATION_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "video": meta.to_dict(),
        "task_description": task_description,
        "models": {},
        "errors": {},
    }


def load_annotation(path: str | Path) -> dict | None:
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _is_leaf(x) -> bool:
    return not isinstance(x, (dict, list))


def _inline(x) -> bool:
    """Containers written on one line: lists of scalars (boxes, centroids, areas, frame
    indices), lists of those (keyframe boxes), RLE masks, and short flat dicts."""
    if isinstance(x, list):
        return all(_is_leaf(v) or (isinstance(v, list) and all(_is_leaf(w) for w in v)) for v in x) \
            and len(json.dumps(x)) <= 120 or all(_is_leaf(v) for v in x)
    if isinstance(x, dict):
        if set(x) == {"size", "counts"}:
            return True
        return all(_is_leaf(v) or (isinstance(v, list) and all(_is_leaf(w) for w in v)) for v in x.values()) \
            and len(json.dumps(x)) <= 100
    return True


def dumps_pretty(obj, indent: int = 2, _level: int = 0) -> str:
    """json.dumps with indentation, but leaf-level lists/dicts kept on one line so
    per-frame boxes and masks stay one line per frame."""
    if indent <= 0:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if _inline(obj):
        return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))
    pad, inner = " " * (indent * _level), " " * (indent * (_level + 1))
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [f"{inner}{json.dumps(str(k), ensure_ascii=False)}: {dumps_pretty(v, indent, _level + 1)}"
                 for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if not obj:
        return "[]"
    items = [inner + dumps_pretty(v, indent, _level + 1) for v in obj]
    return "[\n" + ",\n".join(items) + "\n" + pad + "]"


def save_annotation(annotation: dict, output_dir: str | Path, indent: int = 2) -> Path:
    """Atomic write of one video's annotation json (named after the video).
    indent=0 writes a single compact line."""
    path = annotation_path(output_dir, annotation["video"]["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    annotation["schema_version"] = ANNOTATION_SCHEMA_VERSION
    annotation["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(dumps_pretty(annotation, indent) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path
