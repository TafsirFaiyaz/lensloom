"""Unit tests for organizer.rules (Pass 2B fast heuristic OCR classification)."""

from organizer.config import load_config
from organizer.rules import apply_fast_rules, match_filename_rules


def test_quran_hadith_english_and_arabic_with_diacritics() -> None:
    cfg = load_config()

    en_match = apply_fast_rules("Verily with hardship comes ease. Surah Ash-Sharh 94:6", cfg)
    assert en_match is not None
    assert en_match.primary_label == "quran_hadith"
    assert en_match.confidence >= 0.85

    ar_match = apply_fast_rules("بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ\nرواه صحيح البخاري", cfg)
    assert ar_match is not None
    assert ar_match.primary_label == "quran_hadith"
    assert ar_match.confidence >= 0.90


def test_prompts_code_receipts_and_study_notes_rules() -> None:
    cfg = load_config()

    prompt_match = apply_fast_rules(
        "System prompt: You are a senior systems engineer. Respond only in JSON.",
        cfg,
    )
    assert prompt_match is not None
    assert prompt_match.primary_label == "prompts"
    assert prompt_match.confidence >= 0.85

    code_match = apply_fast_rules(
        "Traceback (most recent call last):\n  def parse_config():\nTypeError: expected str\n$ pytest -v",
        cfg,
    )
    assert code_match is not None
    assert code_match.primary_label == "code_ui"
    assert code_match.confidence >= 0.85

    receipt_match = apply_fast_rules(
        "TAX INVOICE #4421\nSubtotal: BDT 1,250.00\nVAT: BDT 125.00\nGrand Total: BDT 1,375.00",
        cfg,
    )
    assert receipt_match is not None
    assert receipt_match.primary_label == "documents_receipts"
    assert receipt_match.confidence >= 0.85

    study_match = apply_fast_rules(
        "Lecture 7: Graph Algorithms\nTheorem: Dijkstra time complexity O(n log n)\nHomework Exercise 3",
        cfg,
    )
    assert study_match is not None
    assert study_match.primary_label == "notes_study"
    assert study_match.confidence >= 0.80


def test_real_desktop_screenshots_and_arabic_digit_ocr_leakage() -> None:
    cfg = load_config()

    # EasyOCR ['en','ar'] leakage: /mod٤l, v٥.28.7
    cli_match = apply_fast_rules(
        "Qwen Code (v٥.28.7)\nAPI Key\nqwen3 (ollama)\n/mod٤l\nAPI Error: 400 context length",
        cfg,
    )
    assert cli_match is not None
    assert cli_match.primary_label == "code_ui"

    gh_match = apply_fast_rules(
        "Search notifications\nSort by: Newest to oldest\nGroup by: Date\nmeshery/meshery #1234",
        cfg,
    )
    assert gh_match is not None
    assert gh_match.primary_label == "code_ui"

    diagram_match = apply_fast_rules(
        "Hardware-Rooted Persistent Reputation for Federated Learning\nCLIENT\nTPM Identity\nBlockchain Audit Layer",
        cfg,
    )
    assert diagram_match is not None
    assert diagram_match.primary_label == "notes_study"

    job_match = apply_fast_rules(
        "Send your PDF to jobs@uap-bd.edu\nPrescribed Job Application Form\nImportant: Hardcopy applications will NOT be accepted.",
        cfg,
    )
    assert job_match is not None
    assert job_match.primary_label == "documents_receipts"

    discord_match = apply_fast_rules(
        "The Free Pub\n6:44 PM\nrules-and-cooldown\nBlacklisted User Attempted Ticket",
        cfg,
    )
    assert discord_match is not None
    assert discord_match.primary_label == "chats_web"

    game_match = apply_fast_rules(
        "The Legend of Zelda: Ocarina of Time (1998)\nRated E\nNintendo\nLink is tricked by Ganondorf",
        cfg,
    )
    assert game_match is not None
    assert game_match.primary_label == "games"


def test_ambiguous_quotes_and_memes_defer_to_vlm() -> None:
    cfg = load_config()

    assert apply_fast_rules("Stay hungry, stay foolish.", cfg) is None
    assert apply_fast_rules("When the code compiles on the first try", cfg) is None
    assert apply_fast_rules("", cfg) is None


def test_nvidia_game_overlay_filename_rule() -> None:
    cfg = load_config()

    m = match_filename_rules("007 First Light Screenshot 2026.06.08 - 15.34.55.03.png", cfg)
    assert m is not None
    assert m.primary_label == "games"
    assert m.game_title == "007 First Light"
    assert m.confidence >= 0.95

    assert match_filename_rules("Desktop Screenshot 2026.06.08 - 15.34.55.03.png", cfg) is None
    assert match_filename_rules("Screenshot (93).png", cfg) is None
