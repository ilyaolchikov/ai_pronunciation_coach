import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import pronunciation_coach.runtime as runtime
from pronunciation_coach.audio import normalize_audio
from pronunciation_coach.errors import CoachError, ErrorCode
from pronunciation_coach.prompts import get_prompt
from pronunciation_coach.pronunciada_analysis import (
    ZIPA_INT8_CACHE_SHA256,
    ZIPA_INT8_SOURCE_SHA256,
    ZIPA_TOKENS_SHA256,
    PronunciadaAnalyzer,
    pin_pronunciada_download_revision,
    verify_pronunciada_assets,
)
from pronunciation_coach.schemas import WordStatus


@dataclass
class FakePhone:
    ipa: str
    prob: float
    heard: str | None = None


@dataclass
class FakeWord:
    text: str
    prob: float
    phones: list[FakePhone]
    start: float = 0.0
    end: float = 0.0
    omitted: bool = False


@dataclass
class FakeResult:
    words: list[FakeWord]
    prob: float = 0.82
    fluency: float | None = 0.8
    completeness: float | None = 1.0
    scores: dict[str, float] = field(
        default_factory=lambda: {"total": 0.81, "accuracy": 0.75, "fluency": 0.8}
    )
    timing_ms: dict[str, float] = field(default_factory=lambda: {"total": 12.0})
    warnings: list[str] = field(default_factory=list[str])
    audio: dict[str, object] | None = None
    coaching_items: list[dict[str, object]] = field(default_factory=lambda: [])

    def coaching(self, max_items: int | None = None, **gate: object) -> list[dict[str, object]]:
        assert max_items == 4
        assert gate == {"sensitivity": "balanced"}
        return self.coaching_items


class FakeScorer:
    def score(self, audio: object, text: str, strictness: float) -> FakeResult:
        del audio, text
        assert strictness == 0.75
        return FakeResult(
            words=[
                FakeWord("I", 0.95, [FakePhone("aɪ", 0.98)]),
                FakeWord("thought", 0.30, [FakePhone("θ", 0.20, "f")]),
                FakeWord("about", 0.70, [FakePhone("ə", 0.65)]),
                FakeWord("it", 0.85, [FakePhone("ɪ", 0.90)]),
            ]
        )


class NonFiniteScorer:
    def score(self, audio: object, text: str, strictness: float) -> FakeResult:
        del audio, text, strictness
        return FakeResult(
            words=[
                FakeWord("I", float("nan"), [FakePhone("aɪ", 0.98)]),
                FakeWord("thought", 0.9, [FakePhone("θ", 0.9)]),
                FakeWord("about", 0.9, [FakePhone("ə", 0.9)]),
                FakeWord("it", 0.9, [FakePhone("ɪ", 0.9)]),
            ]
        )


class PoorAudioScorer(FakeScorer):
    def score(self, audio: object, text: str, strictness: float) -> FakeResult:
        result = super().score(audio, text, strictness)
        result.audio = {
            "issues": ["too much background noise"],
            "retry_recommended": True,
        }
        return result


class CoachingScorer(FakeScorer):
    def score(self, audio: object, text: str, strictness: float) -> FakeResult:
        result = super().score(audio, text, strictness)
        result.coaching_items = [{"kind": "substitution", "word": "thought"}]
        return result


class GeorgeScorer:
    def score(self, audio: object, text: str, strictness: float) -> FakeResult:
        del audio, text
        assert strictness == 0.75
        return FakeResult(
            words=[
                FakeWord(
                    "George",
                    0.07,
                    [
                        FakePhone("dʒ", 0.25, "ge"),
                        FakePhone("ɔ", 0.53),
                        FakePhone("ɹ", 0.66),
                        FakePhone("dʒ", 0.24, "g"),
                    ],
                ),
                FakeWord("watched", 0.9, [FakePhone("w", 0.9)]),
                FakeWord("the", 0.9, [FakePhone("ð", 0.9)]),
                FakeWord("birds", 0.9, [FakePhone("b", 0.9)]),
                FakeWord("near", 0.9, [FakePhone("n", 0.9)]),
                FakeWord("the", 0.9, [FakePhone("ð", 0.9)]),
                FakeWord("river", 0.9, [FakePhone("ɹ", 0.9)]),
            ]
        )


def test_maps_acceptance_probabilities_to_existing_word_states() -> None:
    analyzer = PronunciadaAnalyzer(FakeScorer(), "test")
    samples = 0.2 * np.sin(2 * np.pi * 220 * np.arange(16_000) / 16_000)

    result = analyzer.analyze(
        get_prompt("thought-about-it"), normalize_audio(samples.astype(np.float32), 16_000)
    )

    assert [word.status for word in result.words] == [
        WordStatus.NO_PROBLEM_DETECTED,
        WordStatus.REVIEW,
        WordStatus.WARNING,
        WordStatus.NO_PROBLEM_DETECTED,
    ]
    assert result.words[1].acceptance_probability == 0.3
    assert result.words[1].phones[0].acceptance_probability == 0.2
    assert result.words[1].phones[0].heard == "f"
    assert result.model.backend == "pronunciada"
    assert result.model.device == "cpu"
    assert result.scoring.policy == "release-pronunciada-v1"
    assert result.scoring.warning_below == 0.8
    assert result.sentence.practice_score == 8.1
    assert result.sentence.accuracy == 0.75
    assert result.sentence.fluency == 0.8
    assert result.sentence.completeness == 1.0
    assert result.audio_quality.retry_recommended is False
    assert result.coaching[0].word == "thought"
    assert "model could not determine" in result.coaching[0].text


def test_rejects_non_finite_model_scores_as_analysis_failure() -> None:
    samples = 0.2 * np.sin(2 * np.pi * 220 * np.arange(16_000) / 16_000)

    with pytest.raises(CoachError) as caught:
        PronunciadaAnalyzer(NonFiniteScorer(), "test").analyze(
            get_prompt("thought-about-it"),
            normalize_audio(samples.astype(np.float32), 16_000),
        )

    assert caught.value.code is ErrorCode.ANALYSIS_FAILED


def test_keeps_recording_relative_word_times_and_skips_unplayable_ranges() -> None:
    class TimedScorer(FakeScorer):
        def score(self, audio: object, text: str, strictness: float) -> FakeResult:
            result = super().score(audio, text, strictness)
            result.words[0].start, result.words[0].end = 0.3, 0.42
            result.words[1].start, result.words[1].end = 0.42, 0.62
            result.words[1].omitted = True
            result.words[2].start, result.words[2].end = 0.62, float("nan")
            result.words[3].start, result.words[3].end = 0.8, 1.02
            return result

    samples = 0.2 * np.sin(2 * np.pi * 220 * np.arange(16_000) / 16_000)
    samples[:4000] = 0
    result = PronunciadaAnalyzer(TimedScorer(), "test").analyze(
        get_prompt("thought-about-it"), normalize_audio(samples.astype(np.float32), 16_000)
    )

    assert result.audio.speech_region is not None and result.audio.speech_region.start_ms > 0
    assert [word.playback.model_dump() if word.playback else None for word in result.words] == [
        {"start_ms": 300, "end_ms": 420},
        None,
        None,
        {"start_ms": 800, "end_ms": 1000},
    ]


def test_exposes_pronunciada_audio_quality() -> None:
    samples = 0.2 * np.sin(2 * np.pi * 220 * np.arange(16_000) / 16_000)

    result = PronunciadaAnalyzer(PoorAudioScorer(), "test").analyze(
        get_prompt("thought-about-it"),
        normalize_audio(samples.astype(np.float32), 16_000),
    )

    assert result.audio_quality.retry_recommended is True
    assert result.audio_quality.issues == ("too much background noise",)
    assert result.warnings == ("too much background noise",)


def test_exposes_at_most_two_balanced_coaching_tips(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_tips(
        items: list[dict[str, object]], max_tips: int, result: object
    ) -> list[dict[str, object]]:
        assert items == [{"kind": "substitution", "word": "thought"}]
        assert max_tips == 2
        assert result is not None
        return [
            {
                "text": "Keep the air flowing for /θ/ in “thought” instead of stopping it.",
                "item": {
                    "word": "thought",
                    "word_index": 1,
                    "expected": "θ",
                    "heard": "t",
                },
            }
        ]

    monkeypatch.setattr("pronunciation_coach.pronunciada_analysis.generate_tips", fake_tips)
    samples = 0.2 * np.sin(2 * np.pi * 220 * np.arange(16_000) / 16_000)

    result = PronunciadaAnalyzer(CoachingScorer(), "test").analyze(
        get_prompt("thought-about-it"),
        normalize_audio(samples.astype(np.float32), 16_000),
    )

    assert result.coaching[0].word == "thought"
    assert result.coaching[0].expected == "θ"
    assert result.coaching[0].heard == "t"
    assert len(result.coaching) == 1


def test_fallback_describes_repeated_rejected_sounds_in_plain_english() -> None:
    samples = 0.2 * np.sin(2 * np.pi * 220 * np.arange(16_000) / 16_000)

    result = PronunciadaAnalyzer(GeorgeScorer(), "test").analyze(
        get_prompt("birds-near-the-river"),
        normalize_audio(samples.astype(np.float32), 16_000),
    )

    tip = result.coaching[0]

    assert tip.text == (
        "Try “George” again. Both “j” sounds need attention, but the model could not determine "
        "a reliable correction."
    )
    assert tip.word == "George"
    assert tip.expected == "dʒ"


def test_runtime_reports_unpinned_assets_as_model_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models" / "zipa-small-crctc-500k"
    model_dir.mkdir(parents=True)
    model = model_dir / "model.int8.emb-enc0-enc1-enc2-enc3-enc4-enc5-final.onnx"
    model.with_suffix(model.suffix + ".json").write_text(
        json.dumps({"source_sha256": "0" * 64}), encoding="utf-8"
    )

    def fake_create(*, threads: int) -> PronunciadaAnalyzer:
        del threads
        return PronunciadaAnalyzer(FakeScorer(), "test")

    monkeypatch.setattr(runtime.PronunciadaAnalyzer, "create", fake_create)
    monkeypatch.setenv("PRONUNCIADA_CACHE", str(tmp_path))

    with pytest.raises(CoachError) as caught:
        runtime.get_analyzer(tmp_path)

    assert caught.value.code is ErrorCode.MODEL_UNAVAILABLE
    assert isinstance(cause := caught.value.__cause__, ValueError)
    assert "source does not match" in str(cause)


def test_verifies_the_pinned_pronunciada_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "models" / "zipa-small-crctc-500k"
    model_dir.mkdir(parents=True)
    model = model_dir / "model.int8.emb-enc0-enc1-enc2-enc3-enc4-enc5-final.onnx"
    model.write_bytes(b"model")
    (model_dir / "tokens.txt").write_bytes(b"tokens")
    model.with_suffix(model.suffix + ".json").write_text(
        json.dumps({"source_sha256": ZIPA_INT8_SOURCE_SHA256}), encoding="utf-8"
    )
    hashes = {model: ZIPA_INT8_CACHE_SHA256, model_dir / "tokens.txt": ZIPA_TOKENS_SHA256}

    def fake_hash(path: Path) -> str:
        return hashes[path]

    monkeypatch.setattr("pronunciation_coach.pronunciada_analysis._file_sha256", fake_hash)

    verify_pronunciada_assets(tmp_path)


def test_pins_pronunciada_model_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    acoustic = SimpleNamespace(HF_URL="mutable")

    def fake_import(_name: str) -> SimpleNamespace:
        return acoustic

    monkeypatch.setattr("pronunciation_coach.pronunciada_analysis.import_module", fake_import)

    pin_pronunciada_download_revision()

    assert "/resolve/dfe87c97662606fa6db90ad06f627d4363314744/" in acoustic.HF_URL
