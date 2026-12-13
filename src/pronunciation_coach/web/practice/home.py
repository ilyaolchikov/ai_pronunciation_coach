"""Pick a short, personalized list of published practice sentences."""

from collections import Counter
from typing import Literal

from django.db.models import F, OuterRef, Subquery
from django.utils import timezone
from ninja import Schema

from pronunciation_coach.web.accounts.models import User
from pronunciation_coach.web.library.models import Difficulty, PracticeUnit
from pronunciation_coach.web.library.services import current_revisions
from pronunciation_coach.web.practice.models import Attempt
from pronunciation_coach.web.practice.progress import recommendation_for

HOME_LIMIT = 10
TARGETED_LIMIT = 5
RETRY_LIMIT = 2
ChoiceKind = Literal["targeted", "retry", "new", "review"]


class PracticeChoice(Schema):
    unit_id: int
    text: str
    reference_audio_url: str | None
    kind: ChoiceKind
    tip: str | None = None


class PracticeHome(Schema):
    target_sound: str | None = None
    choices: list[PracticeChoice]


def _sentence_key(unit: PracticeUnit) -> str:
    return " ".join(unit.text.casefold().split())


def practice_home_for(user: User | None) -> PracticeHome:
    current_units = PracticeUnit.objects.filter(
        revision_id__in=current_revisions().values("pk")
    ).select_related("revision")
    now = timezone.now()
    attempts = Attempt.objects.filter(user=user, created_at__lte=now)
    preferred = (
        attempts.values_list("unit__revision__difficulty", flat=True).first()
        if user is not None
        else None
    ) or Difficulty.BEGINNER
    drill = recommendation_for(attempts, now=now) if user is not None else None
    last_attempt = attempts.filter(unit_id=OuterRef("pk")).values("created_at")[:1]
    units = list(
        current_units.annotate(last_practiced=Subquery(last_attempt)).order_by(
            F("last_practiced").asc(nulls_first=True), "pk"
        )
    )

    choices: list[PracticeChoice] = []
    seen: set[str] = set()
    covered_sounds: set[str] = set()

    def add(unit: PracticeUnit, kind: ChoiceKind, tip: str | None = None) -> None:
        key = _sentence_key(unit)
        if key in seen:
            return
        seen.add(key)
        covered_sounds.update(unit.revision.target_sounds)
        choices.append(
            PracticeChoice(
                unit_id=unit.pk,
                text=unit.text,
                reference_audio_url=unit.reference_audio_url or None,
                kind=kind,
                tip=tip,
            )
        )

    if drill:
        units_per_revision = Counter(unit.revision.pk for unit in units)
        for unit in units:
            if (
                units_per_revision[unit.revision.pk] == 1
                and drill.sound in unit.revision.target_sounds
            ):
                add(unit, "targeted")
                if len(choices) == TARGETED_LIMIT:
                    break
    targeted_count = len(choices)

    if user is not None:
        latest_ids = (
            attempts.order_by("unit_id", "-created_at", "-pk").distinct("unit_id").values("pk")
        )
        recent = (
            attempts.filter(pk__in=Subquery(latest_ids))
            .exclude(tips=[])
            .select_related("unit__revision")[:20]
        )
        for attempt in recent:
            add(attempt.unit, "retry", tip=attempt.tips[0])
            if len(choices) == targeted_count + RETRY_LIMIT:
                break

    fresh = [unit for unit in units if vars(unit)["last_practiced"] is None]
    while len(choices) < HOME_LIMIT and fresh:
        next_unit = min(
            fresh,
            key=lambda unit: (
                unit.revision.difficulty != preferred,
                -len(set(unit.revision.target_sounds) - covered_sounds),
                len(unit.text.split()),
                unit.pk,
            ),
        )
        fresh.remove(next_unit)
        add(next_unit, "new")

    for unit in units:
        if len(choices) >= HOME_LIMIT:
            break
        add(unit, "review")
    return PracticeHome(
        target_sound=drill.sound if drill and targeted_count else None, choices=choices
    )
