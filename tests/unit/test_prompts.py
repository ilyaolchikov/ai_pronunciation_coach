import json
from pathlib import Path
from unittest.mock import patch

import pytest

from pronunciation_coach.errors import CoachError, ErrorCode
from pronunciation_coach.prompts import get_prompt, load_catalogue, load_prompts


def test_loads_twenty_five_prompts() -> None:
    prompts = load_prompts()

    assert len(prompts) == 25
    assert {prompt.id for prompt in prompts} == {
        "thought-about-it",
        "she-sells-seashells",
        "three-free-throws",
        "think-about-it",
        "turn-right-here",
        "the-weather-is-warm-today",
        "please-open-the-blue-door",
        "fresh-fish-swim-fast",
        "the-red-light-is-bright",
        "she-chose-cheap-chairs",
        "very-brave-people-vote",
        "peter-packed-paper-bags",
        "good-kids-can-cook",
        "jane-enjoys-orange-juice",
        "those-three-brothers-think",
        "the-quick-brown-fox",
        "quiet-walk-in-the-park",
        "new-yellow-jacket",
        "birds-near-the-river",
        "bring-three-clean-glasses",
        "measure-the-blue-boxes",
        "child-found-five-coins",
        "open-the-window-gently",
        "train-came-early",
        "short-letter-yesterday",
    }


def test_unknown_prompt_has_stable_error() -> None:
    with pytest.raises(CoachError) as captured:
        get_prompt("missing")

    assert captured.value.code is ErrorCode.PROMPT_UNKNOWN
    assert str(captured.value) == "Unknown prompt: missing"


def test_catalogue_rejects_slug_shared_by_sentence_and_passage(tmp_path: Path) -> None:
    reading = {
        "slug": "practice",
        "title": "Practice",
        "difficulty": "beginner",
        "target_sounds": [],
        "lines": ["First sentence."],
    }
    catalogue = {
        "catalogue_version": 2,
        "locale": "en-us",
        "readings": [reading, {**reading, "lines": ["First sentence.", "Second sentence."]}],
    }
    (tmp_path / "readings.json").write_text(json.dumps(catalogue), encoding="utf-8")

    with (
        patch("pronunciation_coach.prompts.files", return_value=tmp_path),
        pytest.raises(CoachError, match="Reading slugs must be unique") as captured,
    ):
        load_catalogue()

    assert captured.value.code is ErrorCode.CATALOGUE_INVALID
