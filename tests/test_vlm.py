"""Unit tests for organizer.vlm (Pass 3 Ollama loopback client & JSON validation)."""

import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from organizer.config import load_config
from organizer.vlm import (
    OllamaVlmBackend,
    VlmEngine,
    parse_json_payload,
    sanitize_anime_title,
    sanitize_game_title,
    validate_anime_response,
    validate_classification_response,
    validate_game_response,
    validate_scene_response,
)


def test_ollama_backend_enforces_loopback_only() -> None:
    with pytest.raises(ValueError, match="Privacy violation"):
        OllamaVlmBackend(base_url="https://cloud-ollama.example.com")


def test_parse_json_payload_handles_fences_and_extra_text() -> None:
    raw = 'Here is the result:\n```json\n{"primary_label": "memes", "confidence": 0.88}\n```'
    parsed = parse_json_payload(raw)
    assert parsed["primary_label"] == "memes"
    assert parsed["confidence"] == 0.88


def test_validate_classification_sanitizes_hallucinations_and_scene_tags() -> None:
    cfg = load_config()

    # Explicit valid primary_label is respected even when secondary tags exist;
    # non-real-photo category must drop scene_tags.
    res = validate_classification_response(
        {
            "primary_label": "anime",
            "tags": ["anime", "quotes", "fake_category"],
            "scene_tags": ["outdoor", "invented_scene"],
            "confidence": 1.5,
            "reason": "Anime screenshot with subtitle.",
        },
        cfg,
        face_count=0,
    )
    assert res.primary_label == "anime"
    assert res.tags == ["anime", "quotes"]
    assert res.scene_tags == []
    assert res.confidence == 1.0

    # When face_count==0, VLM hallucinating 'others' as "miscellaneous" is stripped
    # and falls back cleanly to the remaining valid tag ('code_ui').
    misc_res = validate_classification_response(
        {
            "primary_label": "others",
            "tags": ["others", "code_ui"],
            "confidence": 0.90,
            "reason": "Terminal window.",
        },
        cfg,
        face_count=0,
    )
    assert misc_res.primary_label == "code_ui"
    assert misc_res.tags == ["code_ui"]

    # Real photo keeps only valid scene_tags from categories.yaml
    real_res = validate_classification_response(
        {
            "primary_label": "scenery_objects",
            "tags": ["scenery_objects"],
            "scene_tags": ["nature", "travel", "unicorn_tag"],
            "confidence": 0.91,
            "reason": "Mountain valley view.",
        },
        cfg,
    )
    assert real_res.primary_label == "scenery_objects"
    assert real_res.scene_tags == ["nature", "travel"]

    # Unknown category falls back to uncategorized with low confidence
    bad_res = validate_classification_response(
        {"primary_label": "spaceships", "tags": ["spaceships"], "confidence": 0.95},
        cfg,
    )
    assert bad_res.primary_label == "uncategorized"
    assert bad_res.confidence <= 0.35

    scene_only = validate_scene_response(
        {"scene_tags": ["food", "indoor", "invalid_tag"], "reason": "Dinner plate indoors."},
        cfg,
    )
    assert scene_only.scene_tags == ["food", "indoor"]


def test_ollama_http_mock_health_classify_and_unload(tmp_path: Path) -> None:
    calls: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, request.url.path, body))

        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5vl:3b"}]})
        if request.url.path == "/api/generate":
            assert body is not None
            if body.get("keep_alive") == 0:
                return httpx.Response(200, json={"done": True})
            payload = {
                "primary_label": "memes",
                "tags": ["memes"],
                "scene_tags": [],
                "confidence": 0.87,
                "reason": "Captioned reaction image.",
            }
            return httpx.Response(200, json={"response": json.dumps(payload)})
        return httpx.Response(404)

    img_path = tmp_path / "meme.png"
    Image.new("RGB", (128, 128), color=(90, 90, 90)).save(img_path)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    backend = OllamaVlmBackend(
        base_url="http://127.0.0.1:11434",
        model="qwen2.5vl:3b",
        http_client=client,
    )
    cfg = load_config()

    with VlmEngine(cfg, backend=backend) as engine:
        health = engine.check_health()
        assert health.reachable is True
        assert health.model_available is True

        result = engine.classify_image(img_path, ocr_text="when tests pass on first run")
        assert result.primary_label == "memes"
        assert result.confidence == 0.87

    client.close()

    # Verify explicit VRAM unload (keep_alive=0) was issued when exiting context manager
    unload_calls = [
        body for _, path, body in calls if path == "/api/generate" and body and body.get("keep_alive") == 0
    ]
    assert len(unload_calls) == 1


def test_anime_title_validation_and_hallucination_guard() -> None:
    assert sanitize_anime_title("Frieren: Beyond Journey's End - Episode 14") == "Frieren: Beyond Journey's End"
    assert sanitize_anime_title("Unknown") == "Unknown"
    assert sanitize_anime_title("anime screenshot") == "Unknown"

    confident = validate_anime_response(
        {
            "anime_title": "Jujutsu Kaisen Ep. 12",
            "characters": ["Gojo Satoru"],
            "confidence": 0.88,
            "reason": "Distinctive white hair and blindfold.",
        },
        min_confidence=0.65,
    )
    assert confident.anime_title == "Jujutsu Kaisen"
    assert confident.characters == ["Gojo Satoru"]

    # Low-confidence guess must safely collapse to "Unknown" (never hallucinate)
    unsure = validate_anime_response(
        {"anime_title": "Naruto", "confidence": 0.42, "reason": "Guessing."},
        min_confidence=0.65,
    )
    assert unsure.anime_title == "Unknown"


def test_game_title_validation_and_hallucination_guard() -> None:
    assert sanitize_game_title("The Legend of Zelda: Ocarina of Time (1998)") == "The Legend of Zelda: Ocarina of Time"
    assert sanitize_game_title("Elden Ring [PS5]") == "Elden Ring"
    assert sanitize_game_title("video game") == "Unknown"

    confident = validate_game_response(
        {"game_title": "Hollow Knight (PC)", "confidence": 0.92, "reason": "Distinctive HUD."},
        min_confidence=0.65,
    )
    assert confident.game_title == "Hollow Knight"

    unsure = validate_game_response(
        {"game_title": "Minecraft", "confidence": 0.30, "reason": "Unsure."},
        min_confidence=0.65,
    )
    assert unsure.game_title == "Unknown"


def test_ollama_backend_resets_poisoned_runner_on_500_and_recovers(tmp_path: Path) -> None:
    attempts = {"generate": 0, "resets": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        if body.get("keep_alive") == 0:
            attempts["resets"] += 1
            return httpx.Response(200, json={"done": True})
        attempts["generate"] += 1
        if attempts["generate"] == 1:
            return httpx.Response(500, json={"error": "prediction aborted, token repeat limit reached"})
        return httpx.Response(
            200,
            json={
                "response": json.dumps(
                    {
                        "primary_label": "games",
                        "tags": ["games"],
                        "scene_tags": [],
                        "confidence": 0.92,
                        "reason": "Recovered after runner reset.",
                    }
                )
            },
        )

    img = tmp_path / "shot.png"
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(img)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    backend = OllamaVlmBackend(base_url="http://127.0.0.1:11434", model="qwen2.5vl:3b", http_client=client)
    cfg = load_config()
    with VlmEngine(cfg, backend=backend) as engine:
        res = engine.classify_image(img)
        assert res.primary_label == "games"
        assert res.confidence == 0.92
    client.close()

    assert attempts["generate"] == 2
    assert attempts["resets"] >= 2  # 1 reset on 500 + 1 unload on close()
