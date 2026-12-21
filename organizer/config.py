"""Typed loader and strict validator for ``categories.yaml``.

Centralizes all taxonomy definitions, priority resolution, confidence
thresholds, offline safety checks, and export template validation so adding or
renaming categories never requires modifying pipeline code.
"""

from __future__ import annotations

from pathlib import Path
from string import Formatter
from typing import Iterable, Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

ExportMode = Literal["hardlink", "symlink", "copy", "move"]

ALLOWED_TEMPLATE_FIELDS: frozenset[str] = frozenset(
    {
        "primary",
        "year",
        "month",
        "year_month",
        "location_country",
        "location_city",
        "event_id",
        "social_tag",
        "anime_title",
        "game_title",
    }
)

LOCAL_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "categories.yaml"


def _validate_template(template: str) -> str:
    if not template or not template.strip():
        raise ValueError("export_template must be a non-empty string")
    if ".." in Path(template).parts:
        raise ValueError(f"export_template cannot contain parent traversal ('..'): {template!r}")

    formatter = Formatter()
    for _, field_name, _, _ in formatter.parse(template):
        if field_name is None:
            continue
        if field_name not in ALLOWED_TEMPLATE_FIELDS:
            allowed = ", ".join(sorted(ALLOWED_TEMPLATE_FIELDS))
            raise ValueError(
                f"Unknown export_template placeholder '{{{field_name}}}'. "
                f"Allowed placeholders: {allowed}"
            )
    return template


class DefaultsConfig(BaseModel):
    confidence_threshold: float = Field(0.70, ge=0.0, le=1.0)
    fallback_category: str = "uncategorized"
    export_mode: ExportMode = "hardlink"
    export_template: str = "{primary}/{year_month}"

    location_inherit_minutes: int = Field(30, ge=0)
    event_gap_hours: float = Field(6.0, gt=0.0)
    event_distance_km: float = Field(50.0, gt=0.0)

    blur_laplacian_threshold: float = Field(100.0, ge=0.0)
    burst_phash_max_distance: int = Field(8, ge=0, le=64)
    burst_window_seconds: int = Field(15, ge=0)

    face_model: str = "buffalo_l"
    me_similarity_threshold: float = Field(0.42, ge=0.0, le=1.0)
    person_similarity_threshold: float = Field(0.45, ge=0.0, le=1.0)
    min_face_det_score: float = Field(0.50, ge=0.0, le=1.0)

    ocr_languages: list[str] = Field(default_factory=lambda: ["en", "ar"])
    ocr_min_confidence: float = Field(0.35, ge=0.0, le=1.0)

    ollama_base_url: str = "http://127.0.0.1:11434"
    vlm_model: str = "qwen2.5vl:3b"
    vlm_max_image_dim: int = Field(1024, ge=256, le=4096)
    vlm_timeout_seconds: int = Field(90, ge=5, le=600)
    vlm_keep_alive: str = "0s"
    anime_title_min_confidence: float = Field(0.65, ge=0.0, le=1.0)
    game_title_min_confidence: float = Field(0.65, ge=0.0, le=1.0)

    @field_validator("export_template")
    @classmethod
    def check_export_template(cls, value: str) -> str:
        return _validate_template(value)

    @field_validator("ollama_base_url")
    @classmethod
    def enforce_local_ollama_only(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError(f"ollama_base_url must use http/https, got {value!r}")
        if parsed.hostname not in LOCAL_HOSTS:
            raise ValueError(
                f"Privacy violation: ollama_base_url must target loopback "
                f"({', '.join(sorted(LOCAL_HOSTS))}), got {parsed.hostname!r}"
            )
        return value.rstrip("/")


class CategorySpec(BaseModel):
    display_name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    is_real_photo: bool = False
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    export_template: str | None = None
    hotkey: str | None = Field(default=None, max_length=1)

    @field_validator("export_template")
    @classmethod
    def check_template(cls, value: str | None) -> str | None:
        if value is not None:
            return _validate_template(value)
        return value


class OrganizerConfig(BaseModel):
    version: str = "1.0"
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    priority: list[str]
    scene_tags: list[str] = Field(default_factory=list)
    social_tags: list[str] = Field(default_factory=list)
    categories: dict[str, CategorySpec]

    @model_validator(mode="after")
    def validate_taxonomy_consistency(self) -> OrganizerConfig:
        category_keys = set(self.categories.keys())
        priority_set = set(self.priority)

        if len(self.priority) != len(priority_set):
            raise ValueError("priority list contains duplicate category names")

        unknown_in_priority = priority_set - category_keys
        if unknown_in_priority:
            raise ValueError(
                f"priority references undefined categories: {sorted(unknown_in_priority)}"
            )

        missing_from_priority = category_keys - priority_set
        if missing_from_priority:
            raise ValueError(
                f"categories missing from priority list: {sorted(missing_from_priority)}"
            )

        if self.defaults.fallback_category not in category_keys:
            raise ValueError(
                f"defaults.fallback_category '{self.defaults.fallback_category}' "
                "is not defined in categories"
            )

        seen_hotkeys: set[str] = set()
        for key, spec in self.categories.items():
            if spec.hotkey is not None:
                if spec.hotkey in seen_hotkeys:
                    raise ValueError(f"Duplicate hotkey {spec.hotkey!r} on category {key!r}")
                seen_hotkeys.add(spec.hotkey)

        return self

    @property
    def category_names(self) -> list[str]:
        """Return all categories ordered by priority."""
        return list(self.priority)

    @property
    def real_photo_categories(self) -> frozenset[str]:
        return frozenset(name for name, spec in self.categories.items() if spec.is_real_photo)

    def is_real_photo(self, category: str) -> bool:
        spec = self.categories.get(category)
        return bool(spec and spec.is_real_photo)

    def threshold_for(self, category: str) -> float:
        spec = self.categories.get(category)
        if spec and spec.confidence_threshold is not None:
            return spec.confidence_threshold
        return self.defaults.confidence_threshold

    def template_for(self, category: str) -> str:
        spec = self.categories.get(category)
        if spec and spec.export_template is not None:
            return spec.export_template
        return self.defaults.export_template

    def resolve_primary(self, tags: Iterable[str]) -> str:
        """Pick one deterministic primary category using the priority order."""
        tag_set = set(tags)
        for candidate in self.priority:
            if candidate in tag_set:
                return candidate
        return self.defaults.fallback_category

    def vlm_category_descriptions(self) -> str:
        """Format category names and descriptions for offline VLM prompts."""
        lines = []
        for name in self.priority:
            spec = self.categories[name]
            lines.append(f"- {name}: {spec.description}")
        return "\n".join(lines)


def load_config(path: str | Path | None = None) -> OrganizerConfig:
    """Load and validate ``categories.yaml`` from disk."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(raw).__name__}")

    return OrganizerConfig.model_validate(raw)
