"""Functions (6) + (7) + (8): SAM2 video propagation prompted with the VLM keyframe boxes.

    VLM keyframe boxes (function 3)  ->  SAM2 box prompts on those frames
    -> propagate forward + backward through the whole video
    -> per frame, per object:
         (6) bounding box   (pixel xyxy)
         (7) segmentation   (COCO RLE)
         (8) tracking       (centroid trajectory, area, visible segments)

For each frame the mask from the pass whose nearest prompt is closest in time wins.
Task objects (group "objects") and robot arms / grippers / hands (group "robot") are
tracked together in one pass.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as mask_utils

from src.config import ROOT, Config
from src.constant import GROUP_OBJECTS, SAM2_GROUPS
from src.services.vlm_detect_objects import KeyframeDetections
from src.utils.logger import get_logger
from src.utils.video import VideoMeta, extract_frames, get_video_meta

log = get_logger("rmat.sam2")


# --------------------------------------------------------------------------- #
# import: the repo root contains the `sam2/` git checkout, which would shadow the
# installed `sam2` python package (sam2/sam2) as a namespace package.
# --------------------------------------------------------------------------- #
def _import_sam2_builder():
    mod = sys.modules.get("sam2")
    if mod is not None and getattr(mod, "__file__", None) is None:  # namespace shadow
        for k in [m for m in sys.modules if m == "sam2" or m.startswith("sam2.")]:
            del sys.modules[k]
    shadow = {str(ROOT.resolve())}
    saved = list(sys.path)
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) not in shadow]
    try:
        from sam2.build_sam import build_sam2_video_predictor
    finally:
        sys.path[:] = saved
    return build_sam2_video_predictor


# --------------------------------------------------------------------------- #
# mask -> annotations
# --------------------------------------------------------------------------- #
def mask_to_rle(mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": [int(s) for s in rle["size"]], "counts": rle["counts"].decode("ascii")}


def rle_to_mask(rle: dict) -> np.ndarray:
    return mask_utils.decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")}).astype(bool)


def _frame_record(mask: np.ndarray, min_area: int) -> dict | None:
    """bbox / centroid / area / rle of one binary mask, None if (almost) empty."""
    area = int(mask.sum())
    if area < max(min_area, 1):
        return None
    ys, xs = np.nonzero(mask)
    return {
        "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
        "centroid": [round(float(xs.mean()), 2), round(float(ys.mean()), 2)],
        "area": area,
        "rle": mask_to_rle(mask),
    }


def _visible_segments(flags: list[bool]) -> list[list[int]]:
    """[[start, end], ...] inclusive frame ranges where flags is True."""
    segs, start = [], None
    for i, v in enumerate(flags + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            segs.append([start, i - 1])
            start = None
    return segs


Key = tuple[str, str]  # (group, label), group: "objects" | "robot"


@dataclass
class Sam2Result:
    """Per tracked item, per frame (index into the lists). Items are grouped
    ("objects" = task objects, "robot" = robot arms / grippers / hands); labels are
    unique within a group, obj_ids are unique over all groups."""
    frame_size: tuple[int, int]                     # (W, H)
    total_frames: int
    obj_ids: dict[Key, int] = field(default_factory=dict)
    prompt_frames: dict[Key, list[int]] = field(default_factory=dict)
    records: dict[Key, list[dict | None]] = field(default_factory=dict)

    @property
    def groups(self) -> list[str]:
        return list(dict.fromkeys(g for g, _ in self.records))

    def _items(self, group: str):
        return [(label, recs) for (g, label), recs in self.records.items() if g == group]

    # (6) bounding boxes during the video, pixel [x1, y1, x2, y2] or None
    def bboxes(self, group: str = GROUP_OBJECTS) -> dict[str, list[list[int] | None]]:
        return {label: [r["bbox"] if r else None for r in recs] for label, recs in self._items(group)}

    # (7) segmentation masks during the video, COCO RLE or None
    def masks(self, group: str = GROUP_OBJECTS) -> dict[str, list[dict | None]]:
        return {label: [r["rle"] if r else None for r in recs] for label, recs in self._items(group)}

    # (8) tracking: trajectory + visibility summary
    def tracks(self, group: str = GROUP_OBJECTS) -> dict[str, dict]:
        out = {}
        for label, recs in self._items(group):
            vis = [r is not None for r in recs]
            pts = [r["centroid"] for r in recs if r]
            out[label] = {
                "obj_id": self.obj_ids[(group, label)],
                "centroids": [r["centroid"] if r else None for r in recs],
                "areas": [r["area"] if r else 0 for r in recs],
                "visible_segments": _visible_segments(vis),
                "visible_ratio": round(sum(vis) / max(len(vis), 1), 4),
                "first_visible_frame": vis.index(True) if any(vis) else None,
                "last_visible_frame": len(vis) - 1 - vis[::-1].index(True) if any(vis) else None,
                "displacement_px": (
                    [round(pts[-1][0] - pts[0][0], 2), round(pts[-1][1] - pts[0][1], 2)] if pts else None
                ),
                "path_length_px": round(sum(float(np.hypot(b[0] - a[0], b[1] - a[1]))
                                            for a, b in zip(pts, pts[1:])), 2),
            }
        return out

    def to_dict(self, with_masks: bool = True) -> dict:
        out = {"frame_size": list(self.frame_size), "total_frames": self.total_frames,
               "bbox_format": "xyxy_pixel", "mask_format": "coco_rle"}
        for group in self.groups:
            bboxes, tracks = self.bboxes(group), self.tracks(group)
            masks = self.masks(group) if with_masks else None
            out[group] = {
                label: {
                    "obj_id": self.obj_ids[(group, label)],
                    "prompt_frames": self.prompt_frames[(group, label)],
                    "bboxes": bboxes[label],                                   # (6)
                    **({"masks": masks[label]} if with_masks else {}),         # (7)
                    "track": {k: v for k, v in tracks[label].items() if k != "obj_id"},  # (8)
                }
                for label in bboxes
            }
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "Sam2Result":
        res = cls(frame_size=tuple(d["frame_size"]), total_frames=d["total_frames"])
        for group in SAM2_GROUPS:
            for label, o in (d.get(group) or {}).items():
                key = (group, label)
                res.obj_ids[key] = o["obj_id"]
                res.prompt_frames[key] = o["prompt_frames"]
                masks = o.get("masks") or [None] * len(o["bboxes"])
                cents, areas = o["track"]["centroids"], o["track"]["areas"]
                res.records[key] = [
                    None if b is None else {"bbox": b, "centroid": c, "area": a, "rle": m}
                    for b, c, a, m in zip(o["bboxes"], cents, areas, masks)
                ]
        return res


# --------------------------------------------------------------------------- #
# SAM2 runner
# --------------------------------------------------------------------------- #
class Sam2Processor:
    def __init__(self, config: str, checkpoint: str | Path, device: str = "cuda",
                 frames_cache_dir: str | Path | None = None):
        self.config = config
        self.checkpoint = str(checkpoint)
        self.device = device
        self.frames_cache_dir = Path(frames_cache_dir or ROOT / ".cache" / "frames")
        self._predictor = None

    @classmethod
    def from_config(cls, cfg: Config) -> "Sam2Processor":
        return cls(cfg.sam2_config, cfg.sam2_checkpoint, cfg.sam2_device, cfg.frames_cache_dir)

    @property
    def predictor(self):
        if self._predictor is None:
            build = _import_sam2_builder()
            if self.device.startswith("cuda") and torch.cuda.get_device_properties(0).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            log.info("loading SAM2 %s", Path(self.checkpoint).name)
            self._predictor = build(self.config, self.checkpoint, device=self.device)
        return self._predictor

    def frames_dir_for(self, video_path: str | Path) -> Path:
        p = Path(video_path).resolve()
        st = p.stat()
        key = hashlib.md5(f"{p}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:8]
        return self.frames_cache_dir / f"{p.stem}_{key}"

    @staticmethod
    def build_prompts(det: KeyframeDetections) -> dict[str, dict[int, np.ndarray]]:
        """{label: {frame_idx: pixel box float32 [x1, y1, x2, y2]}} from the VLM keyframe boxes."""
        prompts = {}
        for label, px_boxes in det.bboxes_px().items():
            for fidx, box in zip(det.frame_indices, px_boxes):
                if box is not None:
                    prompts.setdefault(label, {})[fidx] = np.asarray(box, dtype=np.float32)
        return prompts

    def run(
        self,
        video_path: str | Path,
        detections: KeyframeDetections | dict[str, KeyframeDetections],
        meta: VideoMeta | None = None,
        bidirectional: bool = True,
        min_area_ratio: float = 1e-4,
        offload_video_to_cpu: bool = True,
        keep_frames: bool = False,
    ) -> Sam2Result:
        """`detections`: one KeyframeDetections (group "objects") or {group: KeyframeDetections},
        e.g. {"objects": obj_det, "robot": robot_det}. All groups are tracked in one SAM2 pass."""
        meta = meta or get_video_meta(video_path)
        W, H = meta.width, meta.height
        if isinstance(detections, KeyframeDetections):
            detections = {GROUP_OBJECTS: detections}

        prompts: dict[Key, dict[int, np.ndarray]] = {}
        for group, det in detections.items():
            group_prompts = self.build_prompts(det)
            skipped = [n for n in det.object_names if n not in group_prompts]
            if skipped:
                log.warning("[%s] no VLM box on any keyframe, not tracked: %s", group, skipped)
            for label, d in group_prompts.items():
                prompts[(group, label)] = d
        if not prompts:
            raise ValueError("No valid boxes to prompt SAM2")

        obj_ids = {key: i + 1 for i, key in enumerate(prompts)}
        key_of = {v: k for k, v in obj_ids.items()}
        prompt_frames = {key: sorted(d) for key, d in prompts.items()}
        all_pf = sorted({f for d in prompts.values() for f in d})
        min_area = int(min_area_ratio * W * H)

        frames_dir = self.frames_dir_for(video_path)
        n = extract_frames(video_path, frames_dir)
        if n != meta.total_frames:
            log.warning("decoded %d frames but meta says %d", n, meta.total_frames)

        best: dict[Key, list] = {key: [None] * n for key in prompts}   # (dist, record)

        def collect(frame_idx: int, out_ids, logits, reverse: bool):
            for i, oid in enumerate(out_ids):
                key = key_of[oid]
                pf = prompt_frames[key]
                if reverse:
                    src = [p for p in pf if p >= frame_idx]
                    dist = (min(src) - frame_idx) if src else np.inf
                else:
                    src = [p for p in pf if p <= frame_idx]
                    dist = (frame_idx - max(src)) if src else np.inf
                prev = best[key][frame_idx]
                if prev is None or dist < prev[0]:
                    mask = (logits[i, 0] > 0).cpu().numpy()
                    best[key][frame_idx] = (dist, _frame_record(mask, min_area))

        predictor = self.predictor
        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if self.device.startswith("cuda") \
            else torch.autocast("cpu", enabled=False)
        try:
            with torch.inference_mode(), autocast:
                state = predictor.init_state(video_path=str(frames_dir),
                                             offload_video_to_cpu=offload_video_to_cpu)
                for key, d in prompts.items():
                    for f, box in d.items():
                        predictor.add_new_points_or_box(state, frame_idx=f, obj_id=obj_ids[key], box=box)

                for f, ids, lg in predictor.propagate_in_video(state, start_frame_idx=all_pf[0]):
                    collect(f, ids, lg, reverse=False)
                if bidirectional or all_pf[0] > 0:
                    start = all_pf[-1] if bidirectional else all_pf[0]
                    for f, ids, lg in predictor.propagate_in_video(state, start_frame_idx=start, reverse=True):
                        collect(f, ids, lg, reverse=True)
                predictor.reset_state(state)
                del state
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if not keep_frames:
                shutil.rmtree(frames_dir, ignore_errors=True)

        records = {key: [b[1] if b else None for b in v] for key, v in best.items()}
        return Sam2Result(frame_size=(W, H), total_frames=n, obj_ids=obj_ids,
                          prompt_frames=prompt_frames, records=records)
