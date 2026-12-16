"""Load the input task list and the yaml prompt configs."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

REQUIRED_INPUT_KEYS = ("video_path", "task_description")


def load_json_input(path: str | Path) -> list[dict]:
    """Read a .json (list or single object) or .jsonl file of
    {"video_path": ..., "task_description": ...} items."""
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()

    if path.suffix == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        items = json.loads(text)
        if isinstance(items, dict):
            items = [items]

    for i, item in enumerate(items):
        missing = [k for k in REQUIRED_INPUT_KEYS if k not in item]
        if missing:
            raise ValueError(f"Input element {i} is missing keys: {missing}")
        if not Path(item["video_path"]).is_file():
            raise FileNotFoundError(f"Input element {i}: video not found: {item['video_path']}")
    return items


def load_prompt(path: str | Path) -> dict:
    """Load a prompt yaml. Must contain `system_prompt` and `user_prompt`."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("system_prompt", "user_prompt"):
        if key not in cfg:
            raise ValueError(f"Prompt yaml {path} is missing '{key}'")
    cfg.setdefault("sampling", {})
    cfg.setdefault("media", {})
    return cfg


def build_request_kwargs(cfg: dict, enable_thinking: bool = False) -> dict:
    """OpenAI `chat.completions.create` kwargs from a prompt config."""
    sampling, media = cfg["sampling"], cfg["media"]

    extra_body: dict = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
    if media.get("fps") is not None:
        extra_body["mm_processor_kwargs"] = {"fps": media["fps"]}

    kwargs = dict(
        temperature=sampling.get("temperature", 0.0),
        top_p=sampling.get("top_p", 1.0),
        max_tokens=sampling.get("max_tokens", 1024),
        extra_body=extra_body,
    )
    if cfg.get("response_format") == "json_object":
        kwargs["response_format"] = {"type": "json_object"}
    return kwargs
