"""Visualizations of an annotation json:
  - keyframe montage of the VLM boxes (function 3)
  - annotated video: SAM2 masks/boxes/trajectories (6-8) of task objects and robot parts
    + subtask/action panel and timeline (4-5)
"""
from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.utils.video import read_frames_at

PALETTE_HEX = ["#FF3B30", "#34C759", "#007AFF", "#FF9500", "#AF52DE", "#5AC8FA", "#FFCC00", "#FF2D55"]
PALETTE_BGR = [tuple(int(h[i:i + 2], 16) for i in (5, 3, 1)) for h in PALETTE_HEX]
# robot parts: distinct cool / neutral colors so they are not confused with task objects
ROBOT_PALETTE_HEX = ["#00B8D4", "#FF00E5", "#64DD17", "#651FFF", "#3D5AFE", "#FF6D00"]
ROBOT_PALETTE_BGR = [tuple(int(h[i:i + 2], 16) for i in (5, 3, 1)) for h in ROBOT_PALETTE_HEX]

ACTION_COLORS = {  # BGR
    "reach": (255, 160, 60), "grasp": (60, 60, 230), "lift": (60, 190, 240),
    "move": (80, 200, 80), "place": (200, 90, 200), "release": (230, 200, 60),
    "push": (40, 140, 255), "pull": (180, 120, 40), "rotate": (160, 80, 230),
    "open": (120, 220, 160), "close": (80, 120, 200), "press": (60, 90, 255),
    "insert": (200, 200, 60), "pour": (230, 160, 160), "wipe": (200, 180, 40),
    "idle": (140, 140, 140),
}
SUBTASK_COLORS = [(235, 140, 60), (80, 175, 90), (60, 120, 230), (190, 90, 200), (60, 190, 210), (150, 150, 60)]
_FONT = cv2.FONT_HERSHEY_SIMPLEX


# --------------------------------------------------------------------------- #
# (3) keyframe montage
# --------------------------------------------------------------------------- #
def _get_font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # old Pillow
        return ImageFont.load_default()


def draw_bboxes(image: Image.Image, items: list[dict], colors: dict | None = None,
                title: str | None = None) -> Image.Image:
    """Draw relative (0-1000) boxes. items: [{"label", "bbox_2d": [x1,y1,x2,y2] | None}]."""
    img = image.copy().convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)
    lw = max(2, round(min(W, H) / 200))
    font = _get_font(max(14, round(min(W, H) * 0.03)))
    pad = 4
    colors = colors or {}

    for i, item in enumerate(items):
        box = item.get("bbox_2d")
        if not box:
            continue
        label = item.get("label", "")
        color = colors.get(label, PALETTE_HEX[i % len(PALETTE_HEX)])
        x1, y1, x2, y2 = box
        px1, py1, px2, py2 = (round(x1 / 1000 * W), round(y1 / 1000 * H), round(x2 / 1000 * W), round(y2 / 1000 * H))
        draw.rectangle([px1, py1, px2, py2], outline=color, width=lw)
        if label:
            tb = draw.textbbox((0, 0), label, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ly = py1 - th - pad * 2
            if ly < 0:
                ly = py1
            draw.rectangle([px1, ly, px1 + tw + pad * 2, ly + th + pad * 2], fill=color)
            draw.text((px1 + pad, ly + pad - tb[1]), label, fill="white", font=font)

    if title:
        header_h = int(getattr(font, "size", 20) * 1.9)
        canvas = Image.new("RGB", (W, H + header_h), (30, 30, 30))
        canvas.paste(img, (0, header_h))
        ImageDraw.Draw(canvas).text((10, header_h // 2 - getattr(font, "size", 20) // 2), title,
                                    fill="white", font=font)
        img = canvas
    return img


def make_montage(images: list[Image.Image], cols: int = 3, tile_width: int = 640, pad: int = 8,
                 bg=(255, 255, 255)) -> Image.Image:
    tiles = [im.resize((tile_width, round(im.height * tile_width / im.width)), Image.LANCZOS) for im in images]
    cols = max(1, min(cols, len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    cell_h = max(t.height for t in tiles)
    canvas = Image.new("RGB", (cols * tile_width + (cols + 1) * pad, rows * cell_h + (rows + 1) * pad), bg)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        canvas.paste(t, (pad + c * (tile_width + pad), pad + r * (cell_h + pad)))
    return canvas


def visualize_keyframe_detections(video_path: str, keyframe_detections: dict | list[dict],
                                  save_path: str | Path | None = None, cols: int = 3,
                                  tile_width: int = 640) -> Image.Image:
    """Montage of the keyframes with the VLM boxes. `keyframe_detections` is one
    annotation["keyframe_detections"]-style dict, or a list of them (e.g. objects + robot);
    the second and later groups get the robot palette."""
    groups = keyframe_detections if isinstance(keyframe_detections, list) else [keyframe_detections]
    groups = [g for g in groups if g]
    indices = sorted({i for g in groups for i in g["frame_indices"]})
    names = {}
    for g in groups:
        for i, n in zip(g["frame_indices"], g["frame_names"]):
            names.setdefault(i, n)
    colors = {}
    for gi, g in enumerate(groups):
        pal = PALETTE_HEX if gi == 0 else ROBOT_PALETTE_HEX
        for k, o in enumerate(g["objects"]):
            colors.setdefault(o["label"], pal[k % len(pal)])

    frames = read_frames_at(video_path, indices)
    tiles = []
    for idx in indices:
        items = []
        for g in groups:
            if idx in g["frame_indices"]:
                k = g["frame_indices"].index(idx)
                items += [{"label": o["label"], "bbox_2d": o["bbox_2d"][k]} for o in g["objects"]]
        n_vis = sum(1 for it in items if it["bbox_2d"])
        title = f"frame {idx} ({names[idx]}) - {n_vis}/{len(items)} boxes"
        rgb = Image.fromarray(cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB))
        tiles.append(draw_bboxes(rgb, items, colors, title))
    montage = make_montage(tiles, cols=cols, tile_width=tile_width)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        montage.save(save_path)
    return montage


# --------------------------------------------------------------------------- #
# (4)-(8) annotated video
# --------------------------------------------------------------------------- #
def _wrap(text: str, scale: float, thick: int, max_w: int) -> list[str]:
    lines, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}".strip()
        if cv2.getTextSize(t, _FONT, scale, thick)[0][0] <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _put(img, text, org, scale, color, thick):
    cv2.putText(img, text, org, _FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, _FONT, scale, color, thick, cv2.LINE_AA)


def _segment_lookup(subtasks: list[dict], total: int):
    sub_of = np.full(total, -1, dtype=np.int32)
    act_of = np.full(total, -1, dtype=np.int32)
    for si, st in enumerate(subtasks):
        sub_of[st["start_frame"]: st["end_frame"] + 1] = si
        for ai, a in enumerate(st["actions"]):
            act_of[a["start_frame"]: a["end_frame"] + 1] = ai
    return sub_of, act_of


def _is_end_effector(label: str, entry: dict) -> bool:
    if entry.get("type"):
        return entry["type"] == "end_effector"
    return any(w in label for w in ("gripper", "hand", "end effector"))


def _sam2_items(sam2: dict):
    """(label, entry, BGR color, kind) over all SAM2 groups, kind in {"arm", "end_effector",
    "object"}. Robot parts first so task objects are drawn on top of them."""
    out = []
    for k, (label, o) in enumerate((sam2.get("robot") or {}).items()):
        kind = "end_effector" if _is_end_effector(label, o) else "arm"
        out.append((label, o, ROBOT_PALETTE_BGR[k % len(ROBOT_PALETTE_BGR)], kind))
    for k, (label, o) in enumerate((sam2.get("objects") or {}).items()):
        out.append((label, o, PALETTE_BGR[k % len(PALETTE_BGR)], "object"))
    return out


def _draw_sam2(frame, f: int, sam2: dict, rle_to_mask, trail: int, alpha: float, s: float):
    """Masks + boxes for everything; centroid trajectories for task objects and for
    grippers / hands (longer trail), not for arms."""
    thick = max(1, int(round(s)))
    for label, o, col, kind in _sam2_items(sam2):
        a = alpha * 0.7 if kind != "object" else alpha
        masks = o.get("masks")
        if masks and masks[f] is not None:
            m = rle_to_mask(masks[f])
            frame[m] = (frame[m] * (1 - a) + np.array(col) * a).astype(np.uint8)
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame, cnts, -1, col, thick)
        cents = o["track"]["centroids"]
        n = 0 if kind == "arm" else (2 * trail if kind == "end_effector" else trail)
        pts = [c for c in cents[max(0, f - n): f + 1] if c is not None] if n else []
        for p0, p1 in zip(pts, pts[1:]):
            cv2.line(frame, tuple(map(int, p0)), tuple(map(int, p1)), col, thick + 1, cv2.LINE_AA)
        if kind == "end_effector" and cents[f] is not None:  # tracked point
            cv2.circle(frame, tuple(map(int, cents[f])), max(3, int(4 * s)), col, -1, cv2.LINE_AA)
        box = o["bboxes"][f]
        if box is not None:
            x1, y1, x2, y2 = box
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, thick + 1)
            mark = "*" if f in o["prompt_frames"] else ""
            _put(frame, f"{o['obj_id']}:{label}{mark}", (x1, max(y1 - 6, 14)), 0.55 * s, col, thick)


def _draw_subtasks(frame, f, subtasks, sub_of, act_of, total, fps, s):
    H, W = frame.shape[:2]
    thick = max(1, int(round(s)))
    font_big, font_small = 0.7 * s, 0.5 * s
    pad, bar_h = int(8 * s), int(14 * s)
    si, ai = (sub_of[f], act_of[f]) if f < total else (-1, -1)
    st = subtasks[si] if si >= 0 else None
    ac = st["actions"][ai] if (st and ai >= 0) else None

    lines = []
    if st:
        lines.append((f"Subtask {si + 1}/{len(subtasks)}: {st['description']}", font_big, (255, 255, 255)))
    if ac:
        tgt = f" -> {ac['target']}" if ac["target"] else ""
        lines.append((f"Action: {ac['action'].upper()}{tgt}", font_big, ACTION_COLORS.get(ac["action"], (140, 140, 140))))
        if ac.get("description"):
            lines.append((ac["description"], font_small, (230, 230, 230)))
    rendered = [(ln, sc, col) for text, sc, col in lines for ln in _wrap(text, sc, thick, W - 2 * pad)]
    if rendered:
        panel_h = pad + sum(int(cv2.getTextSize(l, _FONT, sc, thick)[0][1] + 8 * s) for l, sc, _ in rendered) + pad // 2
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (W, panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, dst=frame)
        y = pad
        for ln, sc, col in rendered:
            y += cv2.getTextSize(ln, _FONT, sc, thick)[0][1]
            _put(frame, ln, (pad, y), sc, col, thick)
            y += int(8 * s)

    # timeline: subtasks (top half) + actions (bottom half)
    x0, x1 = pad, W - pad
    bw, half, bar_y0 = x1 - x0, bar_h // 2, H - bar_h - pad
    cv2.rectangle(frame, (x0 - 2, bar_y0 - 2), (x1 + 2, bar_y0 + bar_h + 2), (0, 0, 0), -1)
    for k, sub in enumerate(subtasks):
        xs, xe = x0 + int(bw * sub["start_frame"] / total), x0 + int(bw * (sub["end_frame"] + 1) / total)
        cv2.rectangle(frame, (xs, bar_y0), (xe - 1, bar_y0 + half), SUBTASK_COLORS[k % len(SUBTASK_COLORS)], -1)
        for a in sub["actions"]:
            axs, axe = x0 + int(bw * a["start_frame"] / total), x0 + int(bw * (a["end_frame"] + 1) / total)
            cv2.rectangle(frame, (axs, bar_y0 + half), (axe - 1, bar_y0 + bar_h),
                          ACTION_COLORS.get(a["action"], (140, 140, 140)), -1)
    px = x0 + int(bw * f / total)
    cv2.line(frame, (px, bar_y0 - int(4 * s)), (px, bar_y0 + bar_h + int(4 * s)), (255, 255, 255), thick + 1)
    _put(frame, f"{f / fps:5.1f}s  frame {f}", (x0, bar_y0 - int(8 * s)), font_small, (255, 255, 255), thick)


def _ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:  # pip install imageio-ffmpeg ships a static binary
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def render_annotation_video(video_path: str, annotation: dict, out_path: str | Path, trail: int = 30,
                            alpha: float = 0.45, h264: bool = True) -> str:
    """Video with SAM2 masks/boxes/trajectories and the subtask/action panel + timeline.
    Each part is drawn only if present in the annotation."""
    from src.services.sam2_processing import rle_to_mask  # lazy: pulls torch

    total = annotation["video"]["total_frames"]
    fps = annotation["video"]["fps"]
    subtasks = annotation.get("subtasks") or []
    sam2 = annotation.get("sam2")
    sub_of, act_of = _segment_lookup(subtasks, total) if subtasks else (None, None)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = H / 480

    out_path = str(out_path)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = _ffmpeg_exe() if h264 else None
    tmp = out_path + ".tmp.mp4" if ffmpeg else out_path
    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    f = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if sam2 and f < sam2["total_frames"]:
                _draw_sam2(frame, f, sam2, rle_to_mask, trail, alpha, s)
            if subtasks:
                _draw_subtasks(frame, f, subtasks, sub_of, act_of, total, fps, s)
            writer.write(frame)
            f += 1
    finally:
        cap.release()
        writer.release()
    if tmp != out_path:  # re-encode to h264 so it plays in browsers / Jupyter
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "23", out_path], check=True)
        Path(tmp).unlink()
    return out_path
