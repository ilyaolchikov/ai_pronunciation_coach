"""Typed recording and practice history endpoints."""

from threading import BoundedSemaphore
from typing import Literal, cast
from uuid import UUID

from django.http import HttpRequest
from django.views.decorators.cache import never_cache
from ninja import NinjaAPI, Router, Schema
from ninja.responses import Status
from ninja.security import django_auth

from pronunciation_coach.audio import detect_speech_region, load_audio
from pronunciation_coach.config import MAX_AUDIO_BYTES
from pronunciation_coach.errors import CoachError, ErrorCode
from pronunciation_coach.runtime import get_analyzer
from pronunciation_coach.schemas import AnalysisResult, WordPlayback, WordStatus
from pronunciation_coach.web.accounts.api import router as accounts_router
from pronunciation_coach.web.accounts.models import User
from pronunciation_coach.web.library.api import router as library_router
from pronunciation_coach.web.library.models import PracticeUnit
from pronunciation_coach.web.practice.history import HistoryItem, history_for
from pronunciation_coach.web.practice.home import PracticeHome, practice_home_for
from pronunciation_coach.web.practice.models import Attempt
from pronunciation_coach.web.practice.persistence import find_attempt, save_attempt
from pronunciation_coach.web.practice.progress import Progress, progress_for

scoring_slot = BoundedSemaphore(1)
api = NinjaAPI(title="Pronunciation Coach", openapi_url=None, docs_url=None)
api.add_router("", accounts_router)
api.add_router("/library", library_router)
practice = Router(auth=django_auth)
practice.add_decorator(never_cache, mode="view")  # pyright: ignore[reportUnknownMemberType]
api.add_router("/practice", practice)


class WordHighlight(Schema):
    text: str
    status: WordStatus
    playback: WordPlayback | None


class Metrics(Schema):
    accuracy: float | None = None
    fluency: float | None = None
    completeness: float | None = None


class SavedScored(Schema):
    status: Literal["scored"] = "scored"
    score: float
    metrics: Metrics
    words: list[WordHighlight]
    tips: list[str]
    issues: tuple[str, ...]
    previous_score: float | None


class PublishedUnit(Schema):
    text: str
    title: str
    slug: str
    position: int
    unit_count: int
    next_unit_id: int | None
    reference_audio_url: str | None


class Retry(Schema):
    status: Literal["retry"] = "retry"
    message: str
    issues: tuple[str, ...] = ()


class Problem(Schema):
    code: str
    message: str


def _audio_problem(error: CoachError) -> Status[Problem]:
    status, message = {
        ErrorCode.AUDIO_INVALID: (422, "Select a valid audio recording."),
        ErrorCode.AUDIO_DECODE_FAILED: (415, "Use a WAV, FLAC, or AIFF audio file."),
        ErrorCode.AUDIO_FILE_TOO_LARGE: (413, "Choose a file no larger than 10 MiB."),
        ErrorCode.AUDIO_TOO_LONG: (422, "Keep the recording to 15 seconds or less."),
        ErrorCode.AUDIO_TOO_SHORT: (422, "Record at least 0.25 seconds."),
        ErrorCode.AUDIO_SILENT: (422, "No speech detected. Check your microphone and try again."),
        ErrorCode.MODEL_UNAVAILABLE: (503, "The pronunciation model is unavailable. Try again."),
    }.get(error.code, (500, "The recording could not be scored. Try again."))
    return Status(status, Problem(code=error.code.value, message=message))


def _analyze_recording(
    request: HttpRequest, unit: PracticeUnit
) -> AnalysisResult | Status[Problem]:
    if request.headers.get("Content-Type") != "application/octet-stream":
        return Status(415, Problem(code="content_type", message="Send audio as a binary body."))
    if not scoring_slot.acquire(blocking=False):
        return Status(429, Problem(code="busy", message="The coach is busy. Try again shortly."))

    try:
        data = request.read(MAX_AUDIO_BYTES + 1)
        audio = detect_speech_region(load_audio(data))
        return get_analyzer().analyze_text(
            unit.text,
            audio,
            prompt_id=unit.reading_text.slug,
        )
    except CoachError as error:
        return _audio_problem(error)
    finally:
        scoring_slot.release()


def _retry(result: AnalysisResult) -> Retry:
    return Retry(
        message="Recording unclear. Move closer to your microphone and try again.",
        issues=result.audio_quality.issues,
    )


def _published_unit(unit_id: int) -> PracticeUnit | None:
    return (
        PracticeUnit.objects.select_related("reading_text")
        .filter(pk=unit_id, reading_text__published_at__isnull=False)
        .first()
    )


def _unit_unavailable() -> Status[Problem]:
    return Status(404, Problem(code="not_found", message="This practice sentence is unavailable."))


@practice.get("/units/{unit_id}", auth=None, response={200: PublishedUnit, 404: Problem})
def practice_unit(request: HttpRequest, unit_id: int) -> PublishedUnit | Status[Problem]:
    unit = _published_unit(unit_id)
    if unit is None:
        return _unit_unavailable()
    unit_ids = list(
        PracticeUnit.objects.filter(reading_text_id=unit.reading_text_id).values_list(
            "pk", flat=True
        )
    )
    return PublishedUnit(
        text=unit.text,
        title=unit.reading_text.title,
        slug=unit.reading_text.slug,
        position=unit.position,
        unit_count=len(unit_ids),
        next_unit_id=unit_ids[unit.position] if unit.position < len(unit_ids) else None,
        reference_audio_url=unit.reference_audio_url or None,
    )


def _saved_feedback(attempt: Attempt, unit_id: int) -> SavedScored | Status[Problem]:
    if attempt.unit_id != unit_id:
        return Status(
            409,
            Problem(code="submission_conflict", message="Record again to submit this sentence."),
        )
    return SavedScored(
        score=attempt.score,
        previous_score=None,
        metrics=Metrics(),
        words=[],
        tips=[attempt.tip] if attempt.tip is not None else [],
        issues=(),
    )


def _current_feedback(result: AnalysisResult, previous_score: float | None) -> SavedScored:
    return SavedScored(
        score=result.sentence.practice_score,
        previous_score=previous_score,
        metrics=Metrics(
            accuracy=result.sentence.accuracy,
            fluency=result.sentence.fluency,
            completeness=result.sentence.completeness,
        ),
        words=[
            WordHighlight(text=word.text, status=word.status, playback=word.playback)
            for word in result.words
        ],
        tips=[tip.text for tip in result.coaching],
        issues=result.audio_quality.issues,
    )


@practice.post(
    "/units/{unit_id}/attempts",
    response={200: SavedScored | Retry, (401, 404, 409, 413, 415, 422, 429, 500, 503): Problem},
)
def submit_attempt(
    request: HttpRequest,
    unit_id: int,
) -> SavedScored | Retry | Status[Problem]:
    try:
        submission_id = UUID(request.headers.get("X-Submission-ID", ""))
    except ValueError:
        return Status(422, Problem(code="submission_id", message="Send a valid submission ID."))
    user = cast(User, request.user)
    existing = find_attempt(user, submission_id)
    if existing is not None:
        return _saved_feedback(existing, unit_id)
    unit = _published_unit(unit_id)
    if unit is None:
        return _unit_unavailable()

    result = _analyze_recording(request, unit)
    if isinstance(result, Status):
        return result
    if result.audio_quality.retry_recommended:
        return _retry(result)
    saved = save_attempt(user, unit, submission_id, result)
    if saved is None:
        return Status(
            401, Problem(code="signed_out", message="Sign in again to save your practice.")
        )
    if not saved.created:
        return _saved_feedback(saved.attempt, unit_id)
    return _current_feedback(result, saved.previous_score)


@practice.get("/history", response=list[HistoryItem])
def history(request: HttpRequest) -> list[HistoryItem]:
    return history_for(cast(User, request.user))


@practice.get("/progress", response=Progress)
def progress(request: HttpRequest) -> Progress:
    return progress_for(cast(User, request.user))


@practice.get("/home", auth=None, response=PracticeHome)
def practice_home(request: HttpRequest) -> PracticeHome:
    user = cast(User, request.user) if request.user.is_authenticated else None
    return practice_home_for(user)
