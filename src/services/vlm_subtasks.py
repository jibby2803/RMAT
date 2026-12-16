"""Functions (4) + (5): subtask planning and atomic action types (pull/push/grasp/...)
with time segments, from one VLM call over the whole video (prompt: src/prompts/subtask.yaml).

Segments are returned in seconds and in frame indices of the original video:
    start_frame / end_frame are inclusive, segments are gap-free and cover the video."""
from __future__ import annotations

from pathlib import Path

from src.utils.logger import get_logger
from src.utils.parser import ParseError, extract_json, to_float
from src.utils.video import VideoMeta, get_video_meta, video_file_url
from src.utils.vlm_client import VLMClient

log = get_logger("rmat.subtasks")


# --------------------------------------------------------------------------- #
# messages
# --------------------------------------------------------------------------- #
def build_messages(cfg: dict, video_path: str | Path, task_description: str, duration: float) -> list[dict]:
    user_text = cfg["user_prompt"].format(
        task_description=task_description,
        duration=f"{duration:.1f}",
        action_vocabulary=", ".join(cfg["action_vocabulary"]),
    ).strip()
    return [
        {"role": "system", "content": cfg["system_prompt"].strip()},
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": video_file_url(video_path)}},
                {"type": "text", "text": user_text},
            ],
        },
    ]


# --------------------------------------------------------------------------- #
# segment checks / repair (seconds)
# --------------------------------------------------------------------------- #
def _check_segments(segs: list[dict], lo: float, hi: float, where: str, tol: float) -> None:
    """Strict: non-empty, start<end, in range, ordered, ~contiguous, ~covers [lo, hi]."""
    if not segs:
        raise ParseError(f"{where}: empty")
    for s in segs:
        if not s["start_time"] < s["end_time"]:
            raise ParseError(f"{where}: start>=end ({s['start_time']}, {s['end_time']})")
        if s["start_time"] < lo - tol or s["end_time"] > hi + tol:
            raise ParseError(f"{where}: out of range [{lo:.1f}, {hi:.1f}]")
    for a, b in zip(segs, segs[1:]):
        if b["start_time"] < a["start_time"]:
            raise ParseError(f"{where}: not in temporal order")
        if abs(b["start_time"] - a["end_time"]) > tol:
            raise ParseError(f"{where}: gap/overlap between {a['end_time']} and {b['start_time']}")
    if abs(segs[0]["start_time"] - lo) > tol:
        raise ParseError(f"{where}: first segment must start at {lo:.1f}")
    if abs(segs[-1]["end_time"] - hi) > tol:
        raise ParseError(f"{where}: last segment must end at {hi:.1f}")


def _normalize_segments(segs: list[dict], lo: float, hi: float) -> list[dict]:
    """Clamp, sort, make gap-free: first start=lo, end_i = start_{i+1}, last end=hi.
    Segments that collapse to zero length are dropped."""
    segs = sorted(segs, key=lambda s: s["start_time"])
    for s in segs:
        s["start_time"] = min(max(s["start_time"], lo), hi)
    changed = True
    while changed and segs:
        changed = False
        segs[0]["start_time"] = lo
        for a, b in zip(segs, segs[1:]):
            a["end_time"] = b["start_time"]
        segs[-1]["end_time"] = hi
        keep = [s for s in segs if s["end_time"] - s["start_time"] > 1e-6]
        if len(keep) != len(segs):
            segs, changed = keep, True
    return segs


def _read_times(d: dict, where: str) -> dict:
    return {
        "start_time": to_float(d.get("start_time"), f"{where}.start_time"),
        "end_time": to_float(d.get("end_time"), f"{where}.end_time"),
    }


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
def parse_subtasks(text: str, duration: float, vocabulary: list[str], strict: bool = True,
                   tol: float = 1.0) -> list[dict]:
    data = extract_json(text)
    subs = data.get("subtasks") if isinstance(data, dict) else data
    if not isinstance(subs, list):
        raise ParseError("Expected a list under 'subtasks'")
    vocab = {v.lower() for v in vocabulary}

    out = []
    for k, st in enumerate(subs, start=1):
        if not isinstance(st, dict):
            continue
        sub = {"description": str(st.get("description", "")).strip(),
               **_read_times(st, f"subtask {k}"), "actions": []}
        for j, a in enumerate(st.get("actions") or [], start=1):
            if not isinstance(a, dict):
                continue
            verb = str(a.get("action", "")).strip().lower()
            if verb not in vocab:
                if strict:
                    raise ParseError(f"subtask {k}: action {verb!r} not in vocabulary")
                log.warning("dropping unknown action %r", verb)
                continue
            tgt = a.get("target")
            sub["actions"].append({
                "action": verb,
                "target": None if tgt in (None, "", "null", "none") else str(tgt).strip(),
                "description": str(a.get("description", "")).strip(),
                **_read_times(a, f"subtask {k} action {j}"),
            })
        out.append(sub)

    if not out:
        raise ParseError("No subtasks found")

    if strict:
        _check_segments(out, 0.0, duration, "subtasks", tol)
    out = _normalize_segments(out, 0.0, duration)
    for k, s in enumerate(out, start=1):
        s["id"] = k
        if strict:
            _check_segments(s["actions"], s["start_time"], s["end_time"], f"subtask {k} actions", tol)
        s["actions"] = _normalize_segments(s["actions"], s["start_time"], s["end_time"])
    return out


# --------------------------------------------------------------------------- #
# seconds -> frame indices
# --------------------------------------------------------------------------- #
def add_frame_indices(subtasks: list[dict], total_frames: int, fps: float) -> list[dict]:
    """Add start_frame / end_frame (inclusive, gap-free) and snap times to frames."""

    def conv(segs, lo_idx, hi_idx):
        starts = []
        for s in segs:
            idx = min(max(int(round(s["start_time"] * fps)), lo_idx), hi_idx)
            starts.append(max(idx, starts[-1] if starts else lo_idx))
        if starts:
            starts[0] = lo_idx
        for i, s in enumerate(segs):
            s["start_frame"] = starts[i]
            nxt = starts[i + 1] if i + 1 < len(segs) else hi_idx + 1
            s["end_frame"] = max(nxt - 1, starts[i])
            s["start_time"] = round(s["start_frame"] / fps, 3)
            s["end_time"] = round((s["end_frame"] + 1) / fps, 3)

    conv(subtasks, 0, total_frames - 1)
    for st in subtasks:
        conv(st["actions"], st["start_frame"], st["end_frame"])
    return subtasks


def flatten_actions(subtasks: list[dict]) -> list[dict]:
    """(5) Flat, time-ordered action list with the parent subtask id."""
    out = []
    for st in subtasks:
        for a in st["actions"]:
            out.append({"subtask_id": st["id"], **a})
    return out


# --------------------------------------------------------------------------- #
# main entry
# --------------------------------------------------------------------------- #
def vlm_subtask_action(
    vlm: VLMClient,
    cfg: dict,
    video_path: str | Path,
    task_description: str,
    meta: VideoMeta | None = None,
    max_retries: int = 3,
) -> dict:
    """(4) + (5). Returns {"subtasks": [...with nested actions], "actions": [...flat]}."""
    meta = meta or get_video_meta(video_path)
    vocab = cfg["action_vocabulary"]
    tol = cfg.get("time_tolerance", 1.0)
    messages = build_messages(cfg, video_path, task_description, meta.duration)

    subtasks = vlm.chat_and_parse(
        messages, cfg,
        parse_fn=lambda t: parse_subtasks(t, meta.duration, vocab, strict=True, tol=tol),
        fallback_fn=lambda t: parse_subtasks(t, meta.duration, vocab, strict=False, tol=tol),
        max_retries=max_retries,
    )
    subtasks = add_frame_indices(subtasks, meta.total_frames, meta.fps)
    # stable key order for the output json
    subtasks = [
        {"id": s["id"], "description": s["description"],
         "start_time": s["start_time"], "end_time": s["end_time"],
         "start_frame": s["start_frame"], "end_frame": s["end_frame"],
         "actions": [
             {k: a[k] for k in ("action", "target", "description",
                                "start_time", "end_time", "start_frame", "end_frame")}
             for a in s["actions"]
         ]}
        for s in subtasks
    ]
    return {"subtasks": subtasks, "actions": flatten_actions(subtasks)}
