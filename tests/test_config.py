"""Tests for categories.yaml schema, priority resolution, and offline safety rules."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from organizer.config import DEFAULT_CONFIG_PATH, OrganizerConfig, load_config

EXPECTED_DEFAULT_CATEGORIES = {
    "me",
    "others",
    "quran_hadith",
    "quotes",
    "memes",
    "prompts",
    "documents_receipts",
    "notes_study",
    "code_ui",
    "scenery_objects",
    "anime",
    "games",
    "chats_web",
    "wallpapers_art",
    "uncategorized",
}


def test_default_categories_yaml_loads_and_matches_spec() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)

    assert set(cfg.categories.keys()) == EXPECTED_DEFAULT_CATEGORIES
    assert set(cfg.priority) == EXPECTED_DEFAULT_CATEGORIES
    assert cfg.defaults.fallback_category == "uncategorized"
    assert cfg.defaults.confidence_threshold == pytest.approx(0.70)
    assert cfg.real_photo_categories == frozenset({"me", "others", "scenery_objects"})
    assert "indoor" in cfg.scene_tags
    assert "solo_me" in cfg.social_tags


def test_priority_resolution_is_deterministic() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)

    assert cfg.resolve_primary(["quotes", "me"]) == "me"
    assert cfg.resolve_primary(["wallpapers_art", "quran_hadith", "quotes"]) == "quran_hadith"
    assert cfg.resolve_primary(["wallpapers_art", "anime"]) == "anime"
    assert cfg.resolve_primary(["unknown_tag"]) == "uncategorized"
    assert cfg.resolve_primary([]) == "uncategorized"


def test_per_category_threshold_and_template_overrides() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)

    assert cfg.threshold_for("documents_receipts") == pytest.approx(0.75)
    assert cfg.threshold_for("memes") == pytest.approx(0.70)
    assert cfg.template_for("me") == "{primary}/{year}/{location_city}"
    assert cfg.template_for("prompts") == "{primary}/{year_month}"


def test_rejects_non_local_ollama_url() -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["defaults"]["ollama_base_url"] = "https://api.example.com"

    with pytest.raises(ValidationError, match="Privacy violation"):
        OrganizerConfig.model_validate(raw)


def test_rejects_unknown_export_template_placeholder() -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["categories"]["me"]["export_template"] = "{primary}/{nonexistent_field}"

    with pytest.raises(ValidationError, match="Unknown export_template placeholder"):
        OrganizerConfig.model_validate(raw)


def test_rejects_path_traversal_in_export_template() -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["categories"]["me"]["export_template"] = "../{primary}/{year}"

    with pytest.raises(ValidationError, match="parent traversal"):
        OrganizerConfig.model_validate(raw)


def test_rejects_priority_mismatch() -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["priority"].remove("memes")

    with pytest.raises(ValidationError, match="missing from priority"):
        OrganizerConfig.model_validate(raw)


def test_custom_category_can_be_added_without_code_changes(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    raw["categories"]["recipes"] = {
        "display_name": "Recipes",
        "description": "Cooking recipes and ingredient lists.",
        "is_real_photo": False,
        "export_template": "{primary}/{year}",
    }
    raw["priority"].insert(0, "recipes")

    custom_yaml = tmp_path / "custom_categories.yaml"
    custom_yaml.write_text(yaml.safe_dump(raw), encoding="utf-8")

    cfg = load_config(custom_yaml)
    assert "recipes" in cfg.categories
    assert cfg.resolve_primary(["quotes", "recipes"]) == "recipes"
    assert "- recipes: Cooking recipes and ingredient lists." in cfg.vlm_category_descriptions()
