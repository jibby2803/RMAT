"""Turn raw VLM text into python objects (json, name lists, boxes, numbers)."""
from __future__ import annotations

import json
import re

from src.constant import BBOX_SCALE


class ParseError(ValueError):
    """VLM output could not be parsed into the expected structure."""


# --------------------------------------------------------------------------- #
# json
# --------------------------------------------------------------------------- #
def _strip_noise(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*", "", text, flags=re.DOTALL)  # unclosed think block
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    return (m.group(1) if m else text).strip()


def _loads_lenient(s: str):
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    s = re.sub(r",\s*([}\]])", r"\1", s)  # trailing commas
    s = re.sub(r"\bNone\b", "null", s)
    s = re.sub(r"\bTrue\b", "true", s)
    s = re.sub(r"\bFalse\b", "false", s)
    return json.loads(s)


def _balanced_spans(s: str, open_c: str, close_c: str):
    """Yield every balanced {...} / [...] substring, outermost first (string aware)."""
    start = s.find(open_c)
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(s)):
            c = s[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == open_c:
                depth += 1
            elif c == close_c:
                depth -= 1
                if depth == 0:
                    yield s[start : i + 1]
                    break
        start = s.find(open_c, start + 1)


def extract_json(text: str):
    """Extract the first valid JSON object/array from VLM output. Handles <think> blocks,
    code fences, surrounding prose, trailing commas and python literals."""
    s = _strip_noise(text or "")
    if not s:
        raise ParseError("Empty output")
    try:
        return _loads_lenient(s)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        for span in _balanced_spans(s, open_c, close_c):
            try:
                return _loads_lenient(span)
            except json.JSONDecodeError:
                continue
    raise ParseError("No valid JSON found in output")


# --------------------------------------------------------------------------- #
# names
# --------------------------------------------------------------------------- #
def normalize_name(name: str) -> str:
    return " ".join(str(name).strip().lower().split())


def clean_name_list(value, key: str) -> list[str]:
    """List of non-empty strings -> normalized, deduplicated, order preserved."""
    if not isinstance(value, list):
        raise ParseError(f"'{key}' must be a list")
    seen, out = set(), []
    for v in value:
        if not isinstance(v, str) or not v.strip():
            raise ParseError(f"'{key}' must contain non-empty strings")
        name = normalize_name(v)
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


# --------------------------------------------------------------------------- #
# boxes
# --------------------------------------------------------------------------- #
def clean_box(box, scale: int = BBOX_SCALE) -> list[int] | None:
    """[x1, y1, x2, y2] in [0, scale] -> sorted, clamped ints, or None if missing/invalid."""
    if box is None or not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1, y1, x2, y2 = (min(max(v, 0.0), float(scale)) for v in (x1, y1, x2, y2))
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    return [int(round(v)) for v in (x1, y1, x2, y2)]


def box_rel_to_px(box: list | None, width: int, height: int, scale: int = BBOX_SCALE) -> list[int] | None:
    """Relative [0, scale] box -> pixel box."""
    if box is None:
        return None
    x1, y1, x2, y2 = box
    return [
        int(round(x1 * width / scale)), int(round(y1 * height / scale)),
        int(round(x2 * width / scale)), int(round(y2 * height / scale)),
    ]


def box_px_to_rel(box: list | None, width: int, height: int, scale: int = BBOX_SCALE) -> list[int] | None:
    if box is None:
        return None
    x1, y1, x2, y2 = box
    return [
        int(round(x1 * scale / width)), int(round(y1 * scale / height)),
        int(round(x2 * scale / width)), int(round(y2 * scale / height)),
    ]


# --------------------------------------------------------------------------- #
# numbers
# --------------------------------------------------------------------------- #
def to_float(value, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ParseError(f"{name} must be a number, got {value!r}")
