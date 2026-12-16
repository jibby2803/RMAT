"""Function (3): bounding boxes of a given object list on a few keyframes of a video
(prompt: src/prompts/detect.yaml). One VLM request per keyframe, run in parallel."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.utils.logger import get_logger
from src.utils.parser import ParseError, box_rel_to_px, clean_box, extract_json, normalize_name
from src.utils.video import VideoMeta, frame_to_data_url, get_video_meta, read_frames_at, resolve_keyframes
from src.utils.vlm_client import VLMClient

log = get_logger("rmat.detect")


@dataclass
class KeyframeDetections:
    """Boxes of each object on each keyframe. bboxes[label][k] belongs to frame_indices[k];
    boxes are relative [x1, y1, x2, y2] in 0-1000, or None when not visible."""
    frame_indices: list[int]
    frame_names: list[str]
    frame_timestamps: list[float]
    object_names: list[str]
    bboxes: dict[str, list[list[int] | None]]
    frame_size: tuple[int, int]  # (W, H)
    errors: dict[int, str] = field(default_factory=dict)  # frame index -> error message

    def bboxes_px(self) -> dict[str, list[list[int] | None]]:
        W, H = self.frame_size
        return {k: [box_rel_to_px(b, W, H) for b in v] for k, v in self.bboxes.items()}

    def to_dict(self) -> dict:
        px = self.bboxes_px()
        return {
            "frame_indices": self.frame_indices,
            "frame_names": self.frame_names,
            "frame_timestamps": [round(t, 3) for t in self.frame_timestamps],
            "objects": [
                {"label": n, "bbox_2d": self.bboxes[n], "bbox_px": px[n]} for n in self.object_names
            ],
            **({"errors": {str(k): v for k, v in self.errors.items()}} if self.errors else {}),
        }

    @classmethod
    def from_dict(cls, d: dict, frame_size: tuple[int, int]) -> "KeyframeDetections":
        return cls(
            frame_indices=d["frame_indices"],
            frame_names=d["frame_names"],
            frame_timestamps=d["frame_timestamps"],
            object_names=[o["label"] for o in d["objects"]],
            bboxes={o["label"]: o["bbox_2d"] for o in d["objects"]},
            frame_size=tuple(frame_size),
        )


# --------------------------------------------------------------------------- #
# messages + parsing
# --------------------------------------------------------------------------- #
def build_messages(
    cfg: dict, frame: np.ndarray, frame_name: str, task_description: str, object_names: list[str]
) -> list[dict]:
    user_text = cfg["user_prompt"].format(
        task_description=task_description,
        object_list="\n".join(f"- {n}" for n in object_names),
        frame_name=frame_name,
    ).strip()
    image = {"type": "image_url", "image_url": {"url": frame_to_data_url(frame, cfg.get("max_side"))}}
    return [
        {"role": "system", "content": cfg["system_prompt"].strip()},
        {"role": "user", "content": [image, {"type": "text", "text": user_text}]},
    ]


def parse_frame_detections(text: str, object_names: list[str], strict: bool = True) -> dict[str, list | None]:
    """-> {label: box | None} for exactly `object_names`.
    strict: raise on unknown structure or missing objects (triggers a retry)."""
    data = extract_json(text)
    dets = data.get("detections") if isinstance(data, dict) else data
    if not isinstance(dets, list):
        raise ParseError("Expected a list under 'detections'")

    names = [normalize_name(n) for n in object_names]
    out: dict[str, list | None] = {}
    for item in dets:
        if not isinstance(item, dict):
            continue
        label = normalize_name(item.get("label", ""))
        if label not in names:
            log.debug("dropping unknown label %r", label)
            continue
        box = item.get("bbox_2d")
        # some models wrap a single box in a list: [[x1, y1, x2, y2]]
        if isinstance(box, list) and len(box) == 1 and isinstance(box[0], list):
            box = box[0]
        cleaned = clean_box(box)
        if label not in out or out[label] is None:
            out[label] = cleaned

    missing = [n for n in names if n not in out]
    if missing and strict:
        raise ParseError(f"Missing objects in output: {missing}")
    return {n: out.get(n) for n in names}


# --------------------------------------------------------------------------- #
# main entry
# --------------------------------------------------------------------------- #
def vlm_detect_objects(
    vlm: VLMClient,
    cfg: dict,
    video_path: str | Path,
    task_description: str,
    object_names: list[str],
    meta: VideoMeta | None = None,
    max_retries: int = 3,
) -> KeyframeDetections:
    """(3) Boxes of `object_names` on the keyframes defined in cfg["keyframes"]."""
    meta = meta or get_video_meta(video_path)
    object_names = [normalize_name(n) for n in object_names]
    keyframes = resolve_keyframes(cfg["keyframes"], meta.total_frames)
    indices = [k["index"] for k in keyframes]
    frames = read_frames_at(video_path, indices)

    def detect_one(kf: dict) -> dict[str, list | None]:
        messages = build_messages(cfg, frames[kf["index"]], kf["name"], task_description, object_names)
        return vlm.chat_and_parse(
            messages, cfg,
            parse_fn=lambda t: parse_frame_detections(t, object_names, strict=True),
            fallback_fn=lambda t: parse_frame_detections(t, object_names, strict=False),
            max_retries=max_retries,
        )

    bboxes = {n: [None] * len(keyframes) for n in object_names}
    errors = {}
    with ThreadPoolExecutor(max_workers=cfg.get("max_workers", 8)) as pool:
        futures = [pool.submit(detect_one, kf) for kf in keyframes]
        for k, (kf, fut) in enumerate(zip(keyframes, futures)):
            try:
                result = fut.result()
            except Exception as e:  # keep other keyframes if one fails
                log.error("keyframe %d failed: %s", kf["index"], e)
                errors[kf["index"]] = str(e)
                continue
            for n in object_names:
                bboxes[n][k] = result.get(n)

    return KeyframeDetections(
        frame_indices=indices,
        frame_names=[k["name"] for k in keyframes],
        frame_timestamps=[i / meta.fps for i in indices],
        object_names=object_names,
        bboxes=bboxes,
        frame_size=(meta.width, meta.height),
        errors=errors,
    )
