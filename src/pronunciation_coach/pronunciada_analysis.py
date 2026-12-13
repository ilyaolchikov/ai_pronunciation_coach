"""Pronunciada-backed pronunciation analysis."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Protocol, cast

from pronunciation_coach.audio import NormalizedAudio, detect_speech_region
from pronunciation_coach.errors import CoachError, ErrorCode
from pronunciation_coach.schemas import (
    AnalysisResult,
    AudioQuality,
    CoachingTip,
    ModelMetadata,
    PhoneResult,
    Prompt,
    ScoringSettings,
    SentenceScores,
    WordResult,
    WordStatus,
)

STRICTNESS = 0.75
WARNING_ACCEPTANCE_THRESHOLD = 0.8
REVIEW_ACCEPTANCE_THRESHOLD = 0.5
PRECISION = "int8"
ZIPA_MODEL = "zipa-small-crctc-500k"
ZIPA_REVISION = "dfe87c97662606fa6db90ad06f627d4363314744"
ZIPA_INT8_SOURCE_SHA256 = "d0e28b68164e8b1fbd6105100c01798828aa0855000ce9bbbd1a2cec233adf13"
ZIPA_INT8_CACHE_SHA256 = "36a7cdc229e08c57b6c568fc0a4b6dc697c01f435b09183699b9a1f5b19c034c"
ZIPA_TOKENS_SHA256 = "f8e042a0c9130532b22d03ec7cae2f75a23fbec70c450c31a8efb51787b2b8fe"

LIMITATIONS = (
    "A highlighted word is a calibrated model estimate, not proof of an error.",
    "No problem detected does not mean perfect pronunciation.",
    "Strictness 0.75 is an experimental UI setting and still needs validation on human "
    "recordings from more speakers.",
)


class _PhoneScore(Protocol):
    ipa: str
    prob: float
    heard: str | None


class _WordScore(Protocol):
    text: str
    prob: float

    @property
    def phones(self) -> Sequence[_PhoneScore]: ...


class _SentenceScore(Protocol):
    @property
    def prob(self) -> float: ...

    @property
    def fluency(self) -> float | None: ...

    @property
    def completeness(self) -> float | None: ...

    @property
    def scores(self) -> Mapping[str, float]: ...

    @property
    def words(self) -> Sequence[_WordScore]: ...

    @property
    def warnings(self) -> Sequence[str]: ...

    @property
    def audio(self) -> Mapping[str, object] | None: ...

    def coaching(self, max_items: int | None = None, **gate: object) -> list[dict[str, object]]: ...


class _Scorer(Protocol):
    def score(self, audio: object, text: str, strictness: float) -> _SentenceScore: ...


class _TipGenerator(Protocol):
    def __call__(
        self,
        items: list[dict[str, object]],
        max_tips: int = 3,
        result: object | None = None,
        include_accepted: bool = False,
    ) -> list[dict[str, object]]: ...


generate_tips = cast(_TipGenerator, import_module("pronunciada.tips").__dict__["tips"])


class PronunciadaAnalyzer:
    def __init__(self, scorer: _Scorer, version: str, precision: str = PRECISION) -> None:
        self.scorer = scorer
        self.version = version
        self.precision = precision

    @classmethod
    def create(cls, *, precision: str = PRECISION, threads: int = 4) -> PronunciadaAnalyzer:
        try:
            module = import_module("pronunciada")
        except ImportError as error:
            raise CoachError(ErrorCode.MODEL_UNAVAILABLE, "Pronunciada is not installed") from error
        pin_pronunciada_download_revision()
        scorer_module = import_module("pronunciada.scorer")
        scorer_type = cast(Callable[..., _Scorer], scorer_module.__dict__["Scorer"])
        try:
            scorer = scorer_type("en", precision=precision, threads=threads)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            raise CoachError(ErrorCode.MODEL_UNAVAILABLE, "Pronunciada could not load") from error
        return cls(scorer, str(module.__dict__.get("__version__", "unknown")), precision)

    def analyze(self, prompt: Prompt, audio: NormalizedAudio) -> AnalysisResult:
        return self.analyze_text(
            prompt.text,
            audio,
            prompt_id=prompt.id,
            prompt_version=prompt.catalogue_version,
            expected_words=prompt.words,
        )

    def analyze_text(
        self,
        text: str,
        audio: NormalizedAudio,
        *,
        prompt_id: str,
        prompt_version: int,
        expected_words: tuple[str, ...] | None = None,
    ) -> AnalysisResult:
        if audio.metadata.speech_region is None:
            audio = detect_speech_region(audio)
        started = perf_counter()
        try:
            scored = self.scorer.score(audio.samples, text, strictness=STRICTNESS)
            if not scored.words:
                raise ValueError("Pronunciada returned no words")
            if expected_words is not None:
                self._validate_words(expected_words, scored)
            warnings = list(scored.warnings)
            quality = self._audio_quality(scored)
            warnings.extend(quality.issues)
            sentence = self._sentence_scores(scored)
            words = tuple(self._word_result(word) for word in scored.words)
            result = AnalysisResult(
                prompt_id=prompt_id,
                prompt_catalogue_version=prompt_version,
                expected_text=text,
                audio=audio.metadata,
                model=ModelMetadata(
                    version=self.version,
                    acoustic_model=f"{ZIPA_MODEL}@{ZIPA_REVISION}",
                    precision=self.precision,
                    inference_ms=round((perf_counter() - started) * 1000),
                ),
                scoring=ScoringSettings(
                    strictness=STRICTNESS,
                    review_below=REVIEW_ACCEPTANCE_THRESHOLD,
                    warning_below=WARNING_ACCEPTANCE_THRESHOLD,
                ),
                sentence=sentence,
                words=words,
                coaching=self._coaching_tips(scored, words),
                audio_quality=quality,
                limitations=LIMITATIONS,
                warnings=tuple(dict.fromkeys(warnings)),
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            raise CoachError(ErrorCode.ANALYSIS_FAILED, "Audio could not be analyzed") from error
        return result

    @staticmethod
    def _sentence_scores(scored: _SentenceScore) -> SentenceScores:
        total = scored.scores.get("total", scored.prob)
        return SentenceScores(
            acceptance_probability=scored.prob,
            practice_score=round(total * 10, 1),
            accuracy=scored.scores.get("accuracy"),
            fluency=scored.scores.get("fluency", scored.fluency),
            completeness=scored.scores.get("completeness", scored.completeness),
        )

    @staticmethod
    def _coaching_tips(
        scored: _SentenceScore, words: tuple[WordResult, ...]
    ) -> tuple[CoachingTip, ...]:
        items = scored.coaching(max_items=4, sensitivity="balanced")
        generated = generate_tips(items, max_tips=2, result=scored)
        coaching: list[CoachingTip] = []
        coached_indices: set[int] = set()
        for tip in generated:
            item = cast(dict[str, object], tip["item"])
            word_index = item.get("word_index")
            if isinstance(word_index, int):
                coached_indices.add(word_index)
            coaching.append(
                CoachingTip(
                    text=cast(str, tip["text"]),
                    word=_optional_text(item.get("word")),
                    expected=_optional_text(item.get("expected")),
                    heard=_optional_text(item.get("heard")),
                )
            )
        unexplained = [
            word
            for index, word in enumerate(words)
            if word.status is WordStatus.REVIEW and index not in coached_indices
        ]
        if unexplained:
            least_accepted = min(unexplained, key=lambda word: word.acceptance_probability)
            coaching.append(_fallback_tip(least_accepted))
        return tuple(coaching)

    @staticmethod
    def _audio_quality(scored: _SentenceScore) -> AudioQuality:
        if scored.audio is None:
            return AudioQuality()
        raw_issues = scored.audio.get("issues", ())
        issues = (
            tuple(
                issue
                for issue in cast(Sequence[object], raw_issues)
                if isinstance(issue, str) and issue
            )
            if isinstance(raw_issues, (list, tuple))
            else ()
        )
        return AudioQuality(
            retry_recommended=scored.audio.get("retry_recommended") is True,
            issues=issues,
        )

    @staticmethod
    def _validate_words(expected_words: tuple[str, ...], scored: _SentenceScore) -> None:
        expected = [word.casefold() for word in expected_words]
        actual = [word.text.casefold() for word in scored.words]
        if actual != expected:
            raise ValueError("Pronunciada result words do not match the prompt")

    @staticmethod
    def _word_result(word: _WordScore) -> WordResult:
        if word.prob < REVIEW_ACCEPTANCE_THRESHOLD:
            status = WordStatus.REVIEW
        elif word.prob < WARNING_ACCEPTANCE_THRESHOLD:
            status = WordStatus.WARNING
        else:
            status = WordStatus.NO_PROBLEM_DETECTED
        return WordResult(
            text=word.text,
            status=status,
            acceptance_probability=word.prob,
            phones=tuple(
                PhoneResult(
                    expected=phone.ipa,
                    heard=phone.heard,
                    acceptance_probability=phone.prob,
                )
                for phone in word.phones
            ),
        )


def verify_pronunciada_assets(cache_dir: Path, precision: str) -> None:
    """Refuse a mutable upstream ZIPA download that differs from the benchmarked int8 model."""
    if precision != PRECISION:
        return
    model_dir = cache_dir / "models" / ZIPA_MODEL
    model = model_dir / "model.int8.emb-enc0-enc1-enc2-enc3-enc4-enc5-final.onnx"
    sidecar = model.with_suffix(model.suffix + ".json")
    tokens = model_dir / "tokens.txt"
    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError("Pronunciada ZIPA cache metadata is missing or invalid") from error
    if metadata.get("source_sha256") != ZIPA_INT8_SOURCE_SHA256:
        raise ValueError("Pronunciada ZIPA source does not match the pinned release model")
    if _file_sha256(model) != ZIPA_INT8_CACHE_SHA256 or _file_sha256(tokens) != ZIPA_TOKENS_SHA256:
        raise ValueError("Pronunciada ZIPA cache does not match the pinned release assets")


def pin_pronunciada_download_revision() -> None:
    """Replace Pronunciada 1.1.0's mutable model URL with the benchmarked ZIPA revision."""
    acoustic = import_module("pronunciada.acoustic")
    acoustic.__dict__["HF_URL"] = (
        f"https://huggingface.co/anyspeech/{{name}}/resolve/{ZIPA_REVISION}/{{file}}"
    )


def _file_sha256(path: Path) -> str:
    digest = sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise ValueError(f"Pronunciada asset cannot be read: {path}") from error
    return digest.hexdigest()


def _optional_text(value: object) -> str | None:
    return str(value) if value is not None else None


def _fallback_tip(word: WordResult) -> CoachingTip:
    rejected = [
        phone for phone in word.phones if phone.acceptance_probability < REVIEW_ACCEPTANCE_THRESHOLD
    ]
    expected = rejected[0].expected if rejected else None
    if len(rejected) >= 2 and all(phone.expected == expected for phone in rejected):
        quantity = "Both" if len(rejected) == 2 else f"All {len(rejected)}"
        detail = f"{quantity} {_sound_name(expected)} sounds need attention"
    elif len(rejected) == 1:
        detail = f"The {_sound_name(expected)} sound needs attention"
    elif rejected:
        expected = None
        detail = "Several sounds need attention"
    else:
        detail = "The word needs attention"
    return CoachingTip(
        text=(
            f"Try “{word.text}” again. {detail}, but the model could not determine a reliable "
            "correction."
        ),
        word=word.text,
        expected=expected,
    )


def _sound_name(phone: str | None) -> str:
    if phone is None:
        return "sound"
    familiar = {
        "dʒ": "j",
        "tʃ": "ch",
        "θ": "th",
        "ð": "th",
        "ʃ": "sh",
        "ʒ": "zh",
        "ŋ": "ng",
    }.get(phone)
    if familiar is not None:
        return f"“{familiar}”"
    if phone.isascii() and phone.isalpha():
        return f"“{phone}”"
    return f"/{phone}/"
