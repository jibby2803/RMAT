"""Robot arm(s) + gripper(s)/hand(s) detection on keyframes (prompt: src/prompts/detect_robot.yaml).

Separate from the object detection (function 3) because a dedicated prompt gives better
robot boxes. Two stages:
  1. list the robot parts over the whole video (single arm, dual arm, many hands ...)
  2. box the fixed part list on each keyframe -> KeyframeDetections (same format as objects)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.services.vlm_detect_objects import KeyframeDetections, vlm_detect_objects
from src.utils.logger import get_logger
from src.utils.parser import ParseError, extract_json, normalize_name
from src.utils.video import VideoMeta, get_video_meta, video_file_url
from src.utils.vlm_client import VLMClient

log = get_logger("rmat.robot")

ARM = "arm"
END_EFFECTOR = "end_effector"
_EE_WORDS = ("gripper", "hand", "end effector", "end-effector")


@dataclass
class RobotPart:
    name: str
    type: str  # "arm" | "end_effector"

    def to_dict(self) -> dict:
        return {"name": self.name, "type": self.type}


def _part_type(name: str, declared: str | None) -> str:
    declared = (declared or "").lower()
    if declared == "arm":
        return ARM
    if declared in ("gripper", "hand", "end_effector", "end effector"):
        return END_EFFECTOR
    return END_EFFECTOR if any(w in name for w in _EE_WORDS) else ARM


# --------------------------------------------------------------------------- #
# stage 1: list the robot parts
# --------------------------------------------------------------------------- #
def build_parts_messages(cfg: dict, video_path: str | Path, task_description: str) -> list[dict]:
    user_text = cfg["parts_user_prompt"].format(task_description=task_description).strip()
    return [
        {"role": "system", "content": cfg["parts_system_prompt"].strip()},
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": video_file_url(video_path)}},
                {"type": "text", "text": user_text},
            ],
        },
    ]


def parse_robot_parts(text: str) -> list[RobotPart]:
    data = extract_json(text)
    items = data.get("robot_parts") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ParseError("Expected a list under 'robot_parts'")
    parts, seen = [], set()
    for it in items:
        if isinstance(it, str):
            name, declared = normalize_name(it), None
        elif isinstance(it, dict) and it.get("name"):
            name, declared = normalize_name(it["name"]), it.get("type")
        else:
            continue
        if name and name not in seen:
            seen.add(name)
            parts.append(RobotPart(name, _part_type(name, declared)))
    if not parts:
        raise ParseError("Empty robot part list")
    if not any(p.type == ARM for p in parts):
        raise ParseError("No robot arm in the part list")
    # arms first, then end effectors (stable order for ids / colors)
    return sorted(parts, key=lambda p: (p.type != ARM, parts.index(p)))


def vlm_list_robot_parts(
    vlm: VLMClient, cfg: dict, video_path: str | Path, task_description: str, max_retries: int = 3
) -> list[RobotPart]:
    messages = build_parts_messages(cfg, video_path, task_description)
    try:
        return vlm.chat_and_parse(messages, cfg, parse_fn=parse_robot_parts, max_retries=max_retries)
    except ParseError as e:
        defaults = [normalize_name(n) for n in cfg.get("default_parts", ["robot arm", "robot gripper"])]
        log.warning("robot part listing failed (%s), using defaults %s", e, defaults)
        return [RobotPart(n, _part_type(n, None)) for n in defaults]


# --------------------------------------------------------------------------- #
# stage 2: boxes on keyframes
# --------------------------------------------------------------------------- #
def vlm_detect_robot(
    vlm: VLMClient,
    cfg: dict,
    video_path: str | Path,
    task_description: str,
    meta: VideoMeta | None = None,
    parts: list[RobotPart] | None = None,
    max_retries: int = 3,
) -> tuple[list[RobotPart], KeyframeDetections]:
    """Robot parts + their boxes on the keyframes of cfg["keyframes"].
    Pass `parts` to skip stage 1 (e.g. a known robot setup)."""
    meta = meta or get_video_meta(video_path)
    if parts is None:
        parts = vlm_list_robot_parts(vlm, cfg, video_path, task_description, max_retries)
    det = vlm_detect_objects(vlm, cfg, video_path, task_description, [p.name for p in parts],
                             meta=meta, max_retries=max_retries)
    return parts, det
