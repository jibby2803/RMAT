"""Central configuration. Every value can be overridden with an environment variable
(or a `.env` file at the repo root) so scripts and notebooks share one setup."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:  # optional: python-dotenv
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
except ImportError:
    pass


def _env(name: str, default):
    value = os.environ.get(name)
    if value is None:
        return default
    if isinstance(default, bool):
        return value.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(value)
    if isinstance(default, Path):
        return Path(value)
    return value


@dataclass
class Config:
    # paths
    root: Path = ROOT
    prompt_dir: Path = field(default_factory=lambda: _env("RMAT_PROMPT_DIR", ROOT / "src" / "prompts"))
    output_dir: Path = field(default_factory=lambda: _env("RMAT_OUTPUT_DIR", ROOT / "sample_data" / "output"))
    cache_dir: Path = field(default_factory=lambda: _env("RMAT_CACHE_DIR", ROOT / ".cache"))

    # VLM (vLLM OpenAI-compatible server, see scripts/host_vlm.sh)
    vlm_base_url: str = field(default_factory=lambda: _env("VLM_BASE_URL", "http://localhost:8000/v1"))
    vlm_api_key: str = field(default_factory=lambda: _env("VLM_API_KEY", "EMPTY"))
    vlm_model: str | None = field(default_factory=lambda: _env("VLM_MODEL", None))  # None -> first served model
    vlm_timeout: int = field(default_factory=lambda: _env("VLM_TIMEOUT", 600))
    vlm_max_retries: int = field(default_factory=lambda: _env("VLM_MAX_RETRIES", 3))
    vlm_enable_thinking: bool = field(default_factory=lambda: _env("VLM_ENABLE_THINKING", False))

    # SAM2
    sam2_config: str = field(default_factory=lambda: _env("SAM2_CONFIG", "configs/sam2.1/sam2.1_hiera_l.yaml"))
    sam2_checkpoint: Path = field(
        default_factory=lambda: _env(
            "SAM2_CHECKPOINT", ROOT / "sam2_cpkt" / "checkpoints" / "sam2.1_hiera_large.pt"
        )
    )
    sam2_device: str = field(default_factory=lambda: _env("SAM2_DEVICE", "cuda"))

    def prompt_path(self, name: str) -> Path:
        return self.prompt_dir / name

    @property
    def frames_cache_dir(self) -> Path:
        return self.cache_dir / "frames"


def get_config() -> Config:
    return Config()
