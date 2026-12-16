"""Video helpers. Frames are always read by sequential decoding (no seeking), so a
frame index means the same image everywhere (VLM keyframes, SAM2, visualization)."""
from __future__ import annotations

import ast
import base64
import operator
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# metadata
# --------------------------------------------------------------------------- #
@dataclass
class VideoMeta:
    path: str
    name: str            # file stem, e.g. "episode_00"
    total_frames: int    # exact count (decoded)
    fps: float
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.total_frames / self.fps if self.fps > 0 else 0.0

    @property
    def last_index(self) -> int:
        return self.total_frames - 1

    def to_dict(self) -> dict:
        return {**asdict(self), "duration": round(self.duration, 3)}


def count_frames(video_path: str | Path) -> int:
    """Exact frame count by decoding the whole video once (metadata can be wrong)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    n = 0
    try:
        while cap.grab():
            n += 1
    finally:
        cap.release()
    return n


def get_video_meta(video_path: str | Path, exact: bool = True) -> VideoMeta:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if exact:
        total = count_frames(video_path)
    if total <= 0:
        raise IOError(f"Video has no frames: {video_path}")
    if fps <= 0:
        raise IOError(f"Video has no fps metadata: {video_path}")
    return VideoMeta(str(video_path), Path(video_path).stem, total, fps, w, h)


# --------------------------------------------------------------------------- #
# frame reading
# --------------------------------------------------------------------------- #
def read_frames_at(video_path: str | Path, indices) -> dict[int, np.ndarray]:
    """{index: BGR image} for the requested indices."""
    wanted = set(int(i) for i in indices)
    if not wanted:
        return {}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    out, i, last = {}, 0, max(wanted)
    try:
        while i <= last and cap.grab():
            if i in wanted:
                ok, frame = cap.retrieve()
                if ok:
                    out[i] = frame
            i += 1
    finally:
        cap.release()
    missing = wanted - out.keys()
    if missing:
        raise IOError(f"Could not read frames {sorted(missing)} from {video_path}")
    return out


def iter_frames(video_path: str | Path):
    """Yield (index, BGR frame) for every frame."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            yield i, frame
            i += 1
    finally:
        cap.release()


def extract_frames(video_path: str | Path, out_dir: str | Path, quality: int = 95) -> int:
    """Dump all frames as 00000.jpg, 00001.jpg, ... (SAM2 video predictor input).
    Cached: re-uses the folder if it already holds the right number of frames."""
    out_dir = Path(out_dir)
    done_marker = out_dir / ".done"
    if done_marker.exists():
        return int(done_marker.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    n = 0
    for i, frame in iter_frames(video_path):
        cv2.imwrite(str(out_dir / f"{i:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        n = i + 1
    if n == 0:
        raise IOError(f"No frames decoded from {video_path}")
    done_marker.write_text(str(n))
    return n


# --------------------------------------------------------------------------- #
# encoding for the VLM
# --------------------------------------------------------------------------- #
def frame_to_data_url(frame: np.ndarray, max_side: int | None = None, quality: int = 95) -> str:
    """BGR frame -> base64 JPEG data URL. Relative (0-1000) boxes are resize invariant."""
    if max_side:
        h, w = frame.shape[:2]
        scale = max_side / max(h, w)
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def video_file_url(video_path: str | Path) -> str:
    """file:// url; the file must be under vLLM's --allowed-local-media-path."""
    return f"file://{Path(video_path).resolve()}"


# --------------------------------------------------------------------------- #
# keyframe spec, e.g. "0", "10", "last // 2", "last - 10", "total // 3"
# --------------------------------------------------------------------------- #
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv, ast.USub: operator.neg,
}


def eval_frame_expr(expr: str | int, total_frames: int) -> int:
    """Safely evaluate an integer frame expression. Names: `last` (= total - 1), `total`."""
    if isinstance(expr, int):
        return expr
    names = {"last": total_frames - 1, "total": total_frames}

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported frame expression: {expr!r}")

    return int(_eval(ast.parse(str(expr), mode="eval")))


def resolve_keyframes(spec: list[dict], total_frames: int) -> list[dict]:
    """spec: [{"name": "first frame", "index": "0"}, ...] ->
    [{"name", "index"}] clamped to the video, deduplicated, sorted by index."""
    seen, out = set(), []
    for item in spec:
        idx = min(max(eval_frame_expr(item["index"], total_frames), 0), total_frames - 1)
        if idx in seen:
            continue
        seen.add(idx)
        out.append({"name": item.get("name", f"frame {idx}"), "index": idx})
    return sorted(out, key=lambda d: d["index"])
