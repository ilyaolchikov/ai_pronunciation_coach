"""Validated contracts for the Pronunciada-backed application."""

from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WordStatus(StrEnum):
    NO_PROBLEM_DETECTED = "no_problem_detected"
    WARNING = "warning"
    REVIEW = "review"


class Prompt(ContractModel):
    id: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    text: str = Field(min_length=1)
    locale: Literal["en-us"]


class SpeechRegion(ContractModel):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    duration_ms: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if self.end_ms <= self.start_ms or self.duration_ms != self.end_ms - self.start_ms:
            raise ValueError("speech region bounds are inconsistent")
        return self


class AudioMetadata(ContractModel):
    duration_ms: int = Field(ge=0)
    input_sample_rate_hz: int = Field(gt=0)
    analysis_sample_rate_hz: int = Field(gt=0)
    input_channels: int = Field(ge=1)
    clipped_sample_ratio: float = Field(ge=0.0, le=1.0)
    speech_region: SpeechRegion | None = None


class ModelMetadata(ContractModel):
    backend: Literal["pronunciada"] = "pronunciada"
    version: str
    acoustic_model: str
    precision: str
    device: Literal["cpu"] = "cpu"
    inference_ms: int = Field(ge=0)


class ScoringSettings(ContractModel):
    policy: Literal["release-pronunciada-v1"] = "release-pronunciada-v1"
    strictness: float = Field(ge=0.0)
    review_below: float = Field(ge=0.0, le=1.0)
    warning_below: float = Field(ge=0.0, le=1.0)


class PhoneResult(ContractModel):
    expected: str
    heard: str | None = None
    acceptance_probability: float = Field(ge=0.0, le=1.0)


class WordPlayback(ContractModel):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if self.end_ms <= self.start_ms:
            raise ValueError("word playback must have positive duration")
        return self


class WordResult(ContractModel):
    text: str
    status: WordStatus
    acceptance_probability: float = Field(ge=0.0, le=1.0)
    phones: tuple[PhoneResult, ...]
    # The practice API exposes timings separately from the existing audio CLI output.
    playback: WordPlayback | None = Field(default=None, exclude=True)


class SentenceScores(ContractModel):
    acceptance_probability: float = Field(ge=0.0, le=1.0)
    practice_score: float = Field(ge=0.0, le=10.0)
    accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    fluency: float | None = Field(default=None, ge=0.0, le=1.0)
    completeness: float | None = Field(default=None, ge=0.0, le=1.0)


class CoachingTip(ContractModel):
    text: str = Field(min_length=1)
    word: str | None = None
    expected: str | None = None
    heard: str | None = None


class AudioQuality(ContractModel):
    retry_recommended: bool = False
    issues: tuple[str, ...] = ()


class AnalysisResult(ContractModel):
    schema_version: Literal["2.2"] = "2.2"
    prompt_id: str
    expected_text: str
    audio: AudioMetadata
    model: ModelMetadata
    scoring: ScoringSettings
    sentence: SentenceScores
    words: tuple[WordResult, ...]
    coaching: tuple[CoachingTip, ...] = ()
    audio_quality: AudioQuality = Field(default_factory=AudioQuality)
    limitations: tuple[str, ...]
    warnings: tuple[str, ...] = ()
