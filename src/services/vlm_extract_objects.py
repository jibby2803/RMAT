"""Functions (1) + (2): object list and task-relevant object list from a video
(or image) + task description, in one VLM call (prompt: src/prompts/objects.yaml)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from src.utils.parser import ParseError, clean_name_list, extract_json
from src.utils.video import video_file_url
from src.utils.vlm_client import VLMClient

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class ObjectsResult:
    objects: list[str]                # (1) every object in the scene
    task_relevant_objects: list[str]  # (2) subset needed for the task

    def to_dict(self) -> dict:
        return asdict(self)


def build_messages(cfg: dict, media_path: str | Path, task_description: str) -> list[dict]:
    if Path(media_path).suffix.lower() in IMAGE_SUFFIXES:
        media = {"type": "image_url", "image_url": {"url": video_file_url(media_path)}}
    else:
        media = {"type": "video_url", "video_url": {"url": video_file_url(media_path)}}
    user_text = cfg["user_prompt"].format(task_description=task_description).strip()
    return [
        {"role": "system", "content": cfg["system_prompt"].strip()},
        {"role": "user", "content": [media, {"type": "text", "text": user_text}]},
    ]


def parse_objects_output(text: str, strict: bool = True) -> ObjectsResult:
    data = extract_json(text)
    if not isinstance(data, dict) or "objects" not in data:
        raise ParseError("Missing 'objects'")
    objects = clean_name_list(data["objects"], "objects")
    relevant = clean_name_list(data.get("task_relevant_objects", []), "task_relevant_objects")
    if not objects:
        raise ParseError("Empty object list")

    missing = [n for n in relevant if n not in objects]
    if missing:
        if strict:
            raise ParseError(f"task_relevant_objects not in objects: {missing}")
        objects += missing  # lenient: keep them, the relevant list is what matters downstream
    if strict and not relevant:
        raise ParseError("Empty task_relevant_objects")
    return ObjectsResult(objects=objects, task_relevant_objects=relevant)


def vlm_extract_objects(
    vlm: VLMClient,
    cfg: dict,
    media_path: str | Path,
    task_description: str,
    max_retries: int = 3,
) -> ObjectsResult:
    """(1) + (2). `media_path` is a video or an image under vLLM's allowed media path."""
    messages = build_messages(cfg, media_path, task_description)
    return vlm.chat_and_parse(
        messages, cfg,
        parse_fn=lambda t: parse_objects_output(t, strict=True),
        fallback_fn=lambda t: parse_objects_output(t, strict=False),
        max_retries=max_retries,
    )
