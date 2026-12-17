"""Read-only progress and drill selection from saved, scorable attempts."""

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from fractions import Fraction
from zoneinfo import ZoneInfo

from django.db.models import Count, F, Max, QuerySet, Window
from django.db.models.functions import RowNumber, TruncDate
from django.utils import timezone
from ninja import Schema

from pronunciation_coach.web.accounts.models import Profile, User
from pronunciation_coach.web.library.models import ReadingText
from pronunciation_coach.web.practice.history import HistoryItem, history_for, history_item
from pronunciation_coach.web.practice.models import (
    SOUND_EVIDENCE_DAYS,
    Attempt,
    AttemptSoundEvidence,
)

MIN_FLAGGED_ATTEMPTS = 3
MIN_DISTINCT_SENTENCES = 2
EVIDENCE_ATTEMPTS_PER_SENTENCE = 2


class PracticeDay(Schema):
    date: date
    attempts: int


class PracticeWeek(Schema):
    days: list[PracticeDay]
    practiced_days: int
    goal_days: int | None


class ScoreTrend(Schema):
    position: int
    attempts: list[HistoryItem]


class Drill(Schema):
    slug: str
    title: str
    sound: str
    flagged_attempts: int
    distinct_sentences: int


class Progress(Schema):
    timezone: str
    week: PracticeWeek
    recent_attempts: list[HistoryItem]
    trends: list[ScoreTrend]
    recommendation: Drill | None


@dataclass(slots=True)
class _Evidence:
    assessed: int = 0
    flagged: int = 0
    flagged_attempts: int = 0
    flagged_sentences: set[int] = field(default_factory=set[int])


def _recommend(
    attempts: QuerySet[Attempt],
    version: str,
    eligible_readings: QuerySet[ReadingText],
) -> Drill | None:
    recent = (
        attempts.filter(scoring_version=version)
        .order_by()
        .annotate(
            evidence_rank=Window(
                expression=RowNumber(),
                partition_by=[F("unit_id")],
                order_by=[F("created_at").desc(), F("pk").desc()],
            )
        )
        .filter(evidence_rank__lte=EVIDENCE_ATTEMPTS_PER_SENTENCE)
        .values("pk")
    )
    rows = AttemptSoundEvidence.objects.filter(attempt_id__in=recent).values_list(
        "attempt__unit_id", "sound_counts"
    )
    evidence: dict[str, _Evidence] = {}
    for unit_id, sound_counts in rows:
        for sound, counts in sound_counts.items():
            sample = evidence.setdefault(sound, _Evidence())
            sample.assessed += counts["assessed"]
            sample.flagged += counts["flagged"]
            if counts["flagged"]:
                sample.flagged_attempts += 1
                sample.flagged_sentences.add(unit_id)

    ranked = sorted(
        evidence.items(),
        key=lambda item: (
            -Fraction(item[1].flagged, item[1].assessed),
            -item[1].flagged_attempts,
            item[0],
        ),
    )
    for sound, sample in ranked:
        if (
            sample.flagged_attempts < MIN_FLAGGED_ATTEMPTS
            or len(sample.flagged_sentences) < MIN_DISTINCT_SENTENCES
        ):
            continue
        drill = (
            eligible_readings.filter(target_sounds__contains=[sound])
            .annotate(unit_count=Count("units"))
            .order_by("-unit_count", "title", "pk")
            .first()
        )
        if drill is not None:
            return Drill(
                slug=drill.slug,
                title=drill.title,
                sound=sound,
                flagged_attempts=sample.flagged_attempts,
                distinct_sentences=len(sample.flagged_sentences),
            )
    return None


def _trends(attempts: QuerySet[Attempt]) -> list[ScoreTrend]:
    groups = (
        attempts.order_by()
        .values("unit_id", "scoring_version")
        .annotate(points=Count("pk"), latest=Max("created_at"))
        .filter(points__gte=2)
        .order_by("-latest", "unit_id", "scoring_version")[:5]
    )
    trends: list[ScoreTrend] = []
    for group in groups:
        recent = list(
            attempts.filter(
                unit_id=group["unit_id"],
                scoring_version=group["scoring_version"],
            ).select_related("unit__reading_text")[:12]
        )
        if recent:
            trends.append(
                ScoreTrend(
                    position=recent[0].unit.position,
                    attempts=[history_item(attempt) for attempt in reversed(recent)],
                )
            )
    return trends


def recommendation_for(
    attempts: QuerySet[Attempt],
    *,
    now: datetime,
    eligible_readings: QuerySet[ReadingText] | None = None,
) -> Drill | None:
    latest_version = attempts.values_list("scoring_version", flat=True).first()
    if latest_version is None:
        return None
    if eligible_readings is None:
        eligible_readings = ReadingText.objects.filter(published_at__isnull=False)
    return _recommend(
        attempts.filter(created_at__gte=now - timedelta(days=SOUND_EVIDENCE_DAYS)),
        latest_version,
        eligible_readings,
    )


def progress_for(user: User) -> Progress:
    profile = Profile.objects.filter(user=user).first()
    zone = ZoneInfo(profile.timezone if profile else "UTC")
    now = timezone.now()
    today = now.astimezone(zone).date()
    monday = today - timedelta(days=today.weekday())
    week_start = datetime.combine(monday, time.min, tzinfo=zone)
    attempts = Attempt.objects.filter(user=user, created_at__lte=now)
    rows = (
        attempts.filter(created_at__gte=week_start)
        .order_by()
        .annotate(day=TruncDate("created_at", tzinfo=zone))
        .values("day")
        .annotate(total=Count("pk"))
    )
    counts = {row["day"]: row["total"] for row in rows}
    week = [
        PracticeDay(
            date=monday + timedelta(days=i), attempts=counts.get(monday + timedelta(days=i), 0)
        )
        for i in range(7)
    ]
    return Progress(
        timezone=zone.key,
        week=PracticeWeek(
            days=week,
            practiced_days=len(counts),
            goal_days=profile.weekly_goal if profile else None,
        ),
        recent_attempts=history_for(user, limit=5),
        trends=_trends(attempts),
        recommendation=recommendation_for(attempts, now=now),
    )
