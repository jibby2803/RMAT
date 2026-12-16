"""Thin wrapper around the vLLM OpenAI-compatible server."""
from __future__ import annotations

from typing import Callable, TypeVar

from openai import OpenAI

from src.config import Config
from src.utils.input_processor import build_request_kwargs
from src.utils.logger import get_logger
from src.utils.parser import ParseError

T = TypeVar("T")
log = get_logger("rmat.vlm")


class VLMClient:
    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        model: str | None = None,
        timeout: int = 600,
        enable_thinking: bool = False,
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model or self.client.models.list().data[0].id
        self.enable_thinking = enable_thinking

    @classmethod
    def from_config(cls, cfg: Config) -> "VLMClient":
        return cls(cfg.vlm_base_url, cfg.vlm_api_key, cfg.vlm_model, cfg.vlm_timeout, cfg.vlm_enable_thinking)

    def chat(self, messages: list[dict], prompt_cfg: dict, temperature: float | None = None) -> tuple[str, str]:
        """One request. Returns (text, finish_reason)."""
        kwargs = build_request_kwargs(prompt_cfg, self.enable_thinking)
        if temperature is not None:
            kwargs["temperature"] = temperature
        resp = self.client.chat.completions.create(model=self.model, messages=messages, **kwargs)
        choice = resp.choices[0]
        return choice.message.content or "", choice.finish_reason

    def chat_and_parse(
        self,
        messages: list[dict],
        prompt_cfg: dict,
        parse_fn: Callable[[str], T],
        max_retries: int = 3,
        fallback_fn: Callable[[str], T] | None = None,
        temperature_step: float = 0.1,
    ) -> T:
        """Call the VLM and parse; on ParseError retry with a slightly higher temperature.
        If every attempt fails and `fallback_fn` is given (e.g. a lenient parser),
        it is applied to the last raw output."""
        base_temp = prompt_cfg["sampling"].get("temperature", 0.0)
        raw, last_err = "", None
        for attempt in range(1, max_retries + 1):
            raw, finish = self.chat(messages, prompt_cfg, base_temp + temperature_step * (attempt - 1))
            if finish == "length":
                log.warning("attempt %d/%d: output truncated (max_tokens)", attempt, max_retries)
            try:
                return parse_fn(raw)
            except (ParseError, ValueError, KeyError, TypeError) as e:
                last_err = e
                log.warning("attempt %d/%d: parse failed: %s", attempt, max_retries, e)
        if fallback_fn is not None:
            log.warning("all strict attempts failed, using lenient parser on last output")
            return fallback_fn(raw)
        raise ParseError(f"Failed after {max_retries} attempts: {last_err}\nLast raw output:\n{raw[:2000]}")
