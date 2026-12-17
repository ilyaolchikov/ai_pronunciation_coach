"""Pick a short, personalized list of published practice sentences."""

from collections.abc import Iterator
from itertools import count
from typing import Literal, TypeVar

from django.db.models import (
    Case,
    Exists,
    Func,
    IntegerField,
    Max,
    Model,
    OuterRef,
    QuerySet,
    Subquery,
    Value,
    When,
)
from django.utils import timezone
from ninja import Schema

from pronunciation_coach.web.accounts.models import User
from pronunciation_coach.web.library.models import Difficulty, PracticeUnit, ReadingText
from pronunciation_coach.web.practice.models import Attempt
from pronunciation_coach.web.practice.progress import recommendation_for

HOME_LIMIT = 10
TARGETED_LIMIT = 5
RETRY_LIMIT = 2
ChoiceKind = Literal["targeted", "retry", "new", "review"]
_Candidate = TypeVar("_Candidate", bound=Model)

# Match the whitespace recognized by str.split(), including non-breaking spaces.
WORD_PATTERN = "[^\t\n\v\f\r\x1c-\x1f \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+"


class PracticeChoice(Schema):
    unit_id: int
    text: str
    reference_audio_url: str | None
    kind: ChoiceKind
    tip: str | None = None


class PracticeHome(Schema):
    target_sound: str | None = None
    choices: list[PracticeChoice]


def _candidates(rows: QuerySet[_Candidate]) -> Iterator[_Candidate]:
    # A page can contain duplicates of a sentence already selected for the queue.
    for start in count(0, HOME_LIMIT):
        page = list(rows[start : start + HOME_LIMIT])
        yield from page
        if len(page) < HOME_LIMIT:
            return


def practice_home_for(user: User | None) -> PracticeHome:
    published_units = PracticeUnit.objects.filter(reading_text__published_at__isnull=False)
    now = timezone.now()
    attempts = Attempt.objects.filter(user=user, created_at__lte=now)
    preferred = (
        attempts.values_list("unit__reading_text__difficulty", flat=True).first()
        if user is not None
        else None
    ) or Difficulty.BEGINNER
    unit_attempts = attempts.filter(unit_id=OuterRef("pk"))
    fresh = published_units if user is None else published_units.filter(~Exists(unit_attempts))
    practiced = (
        published_units.filter(attempt__user=user, attempt__created_at__lte=now)
        .alias(last_practiced=Max("attempt__created_at"))
        .order_by("last_practiced", "pk")
    )

    choices: dict[str, PracticeChoice] = {}

    def add(unit: PracticeUnit, kind: ChoiceKind, tip: str | None = None) -> None:
        key = " ".join(unit.text.casefold().split())
        if key in choices:
            return
        choices[key] = PracticeChoice(
            unit_id=unit.pk,
            text=unit.text,
            reference_audio_url=unit.reference_audio_url or None,
            kind=kind,
            tip=tip,
        )

    def fill(units: QuerySet[PracticeUnit], kind: ChoiceKind, limit: int) -> None:
        if len(choices) >= limit:
            return
        for unit in _candidates(units):
            add(unit, kind)
            if len(choices) == limit:
                return

    target_sound = None
    if user is not None:
        reading_units = PracticeUnit.objects.filter(reading_text_id=OuterRef("pk"))
        single_sentences = ReadingText.objects.filter(
            Exists(reading_units), ~Exists(reading_units[1:2]), published_at__isnull=False
        )
        drill = recommendation_for(attempts, now=now, eligible_readings=single_sentences)
        if drill is not None:
            targets = single_sentences.filter(target_sounds__contains=[drill.sound])
            fill(fresh.filter(reading_text__in=targets).order_by("pk"), "targeted", TARGETED_LIMIT)
            fill(practiced.filter(reading_text__in=targets), "targeted", TARGETED_LIMIT)
            if choices:
                target_sound = drill.sound

        retry_limit = len(choices) + RETRY_LIMIT
        latest_ids = (
            attempts.order_by("unit_id", "-created_at", "-pk").distinct("unit_id").values("pk")
        )
        recent = attempts.filter(pk__in=Subquery(latest_ids), tip__isnull=False).select_related(
            "unit"
        )
        for attempt in _candidates(recent):
            add(attempt.unit, "retry", tip=attempt.tip)
            if len(choices) == retry_limit:
                break

    ranked_fresh = (
        fresh.exclude(pk__in=[choice.unit_id for choice in choices.values()])
        .alias(
            difficulty_rank=Case(When(reading_text__difficulty=preferred, then=0), default=1),
            word_count=Func(
                "text",
                Value(WORD_PATTERN),
                function="regexp_count",
                output_field=IntegerField(),
            ),
        )
        .order_by("difficulty_rank", "word_count", "pk")
    )
    fill(ranked_fresh, "new", HOME_LIMIT)

    if user is not None:
        fill(practiced, "review", HOME_LIMIT)
    return PracticeHome(target_sound=target_sound, choices=list(choices.values()))
