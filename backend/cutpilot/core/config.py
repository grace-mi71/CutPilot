"""Typed settings, loaded from the environment or a local .env.

Two values here are load-bearing beyond convenience:

    gemini_model    pinned, not "latest". Week 11 compares three interaction
                    conditions against each other; if the model shifts under
                    the measurements the comparison means nothing.
    device          every inference path takes a CPU fallback, so a broken CUDA
                    install stops inference without stopping development.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(BACKEND_ROOT / ".env", PROJECT_ROOT / ".env"),
        env_prefix="CUTPILOT_",
        extra="ignore",
    )

    # ---- LLM -------------------------------------------------------------
    llm_provider: Literal["auto", "gemini", "offline"] = "auto"
    """auto = Gemini when a key is set, otherwise the offline keyword planner,
    so the interface can be built and demoed without a key or quota."""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.6-flash"
    """Pinned deliberately. Bump it as a decision, not as a side effect.

    2.5 Flash, the original pin, is closed to accounts that never used it and
    retired on Cloud on 2026-10-20. 3.8 Flash is newer but its free tier was
    unusable when probed on 2026-10-23: three of five calls returned 503 and one
    success took 235s. 3.6 Flash costs the same and answered in under 2s."""

    gemini_fallback_models: list[str] = Field(default_factory=lambda: ["gemini-3.8-flash"])
    """Tried in order once the primary is exhausted. A demo that dies on one
    overloaded model is the failure the plan warned about from the start."""

    planner_thinking_level: str = "low"
    """Intent parsing gains little from long reasoning: an early probe spent 279
    thinking tokens to emit 59 tokens of plan."""

    grounding_thinking_level: str = "minimal"
    """Detection wants none. 3.6 accepts "minimal"; 3.8 rejects it with a 400."""

    llm_cache_enabled: bool = True
    llm_timeout_seconds: float = 45.0
    """Per attempt. A 235-second answer is a failure, not a slow success."""

    llm_max_attempts: int = 3
    """Attempts per model on retryable errors (overload, rate limit, timeout)."""

    llm_seed: int = 7

    llm_budget_usd: float = 30.0
    """Hard stop on estimated spend, counted across restarts (outputs/.llm_cache/
    spend.json). 30 USD leaves headroom under a 50-60k KRW ceiling for the
    estimate being off and for billing lag. Delete the ledger to reset."""

    llm_price_input_per_million: float = 1.50
    llm_price_output_per_million: float = 7.50
    """USD per 1M tokens, thinking billed as output. Set high on purpose: the
    pricing page listed 3.6 Flash at 0.75 / 3.75 until 2026-12-31 and 1.50 /
    7.50 from 2027. Check it before relying on the numbers."""

    # ---- Inference -------------------------------------------------------
    device: Literal["auto", "cuda", "cpu"] = "auto"
    person_model: str = "yolo11n.pt"
    face_model: str = "yolo11n-face.pt"
    plate_model: str = "yolo11n-plate.pt"
    detect_confidence: float = 0.35
    split_tracks_at_cuts: bool = True
    """Split tracks at hard cuts (vision/shots.py). Without it, an edited film
    hands one person's id to someone else in the next shot."""

    estimate_faces: bool = True
    """Give every person a face track estimated from the top of their box
    (vision/heads.py) while no face detector is installed. Without it, any
    "blur the face" request selects nobody."""

    # ---- Ingest ----------------------------------------------------------
    proxy_height: int = 480
    sprite_interval: float = 1.0
    sprite_thumb_width: int = 160
    sprite_columns: int = 20
    max_video_seconds: float = 180.0
    """Uploads are capped while the pipeline is young; long clips turn a slow
    render into a stalled demo."""

    # ---- Editing ---------------------------------------------------------
    default_blur_strength: int = 25
    default_mosaic_strength: int = 20
    reframe_smoothing_window: float = 1.0
    """Seconds of trajectory averaged to keep the crop from jittering."""

    # ---- API -------------------------------------------------------------
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    # ---- Paths -----------------------------------------------------------
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    output_dir: Path = Field(default=PROJECT_ROOT / "outputs")
    weights_dir: Path = Field(default=PROJECT_ROOT / "weights")
    cache_dir: Path = Field(default=PROJECT_ROOT / "outputs" / ".llm_cache")

    @field_validator("data_dir", "output_dir", "weights_dir", "cache_dir", mode="after")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @property
    def has_llm(self) -> bool:
        return bool(self.gemini_api_key)

    def resolved_device(self) -> str:
        """Resolve "auto" to cuda only if a CUDA kernel can actually run.

        torch.cuda.is_available() returns True on a card whose architecture the
        build has no kernels for, which fails much later and much less clearly.
        """
        if self.device != "auto":
            return self.device
        try:
            import torch
        except ImportError:
            return "cpu"
        if not torch.cuda.is_available():
            return "cpu"
        major, minor = torch.cuda.get_device_capability()
        return "cuda" if f"sm_{major}{minor}" in torch.cuda.get_arch_list() else "cpu"

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.output_dir, self.weights_dir, self.cache_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
