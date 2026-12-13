"""Read-only progress and drill selection from saved, scorable attempts."""

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from fractions import Fraction
from zoneinfo import ZoneInfo

from django.db.models import Count, F, Max, Q, QuerySet, Window
from django.db.models.functions import RowNumber, TruncDate
from django.utils import timezone
from ninja import Schema

from pronunciation_coach.pronunciada_analysis import REVIEW_ACCEPTANCE_THRESHOLD
from pronunciation_coach.web.accounts.models import Profile, User
from pronunciation_coach.web.library.services import current_revisions
from pronunciation_coach.web.practice.history import HistoryItem, history_for, history_item
from pronunciation_coach.web.practice.models import Attempt, AttemptPhone

MIN_FLAGGED_ATTEMPTS = 3
MIN_DISTINCT_SENTENCES = 2
EVIDENCE_ATTEMPTS_PER_SENTENCE = 2
EVIDENCE_DAYS = 30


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
    flagged_sentences: set[tuple[int, int]] = field(default_factory=set[tuple[int, int]])


def _recommend(attempts: QuerySet[Attempt], version: str) -> Drill | None:
    # A new revision of the same sentence slot still counts as the same practice context.
    recent = (
        attempts.filter(scoring_version=version)
        .order_by()
        .annotate(
            evidence_rank=Window(
                expression=RowNumber(),
                partition_by=[F("unit__revision__reading_text_id"), F("unit__position")],
                order_by=[F("created_at").desc(), F("pk").desc()],
            )
        )
        .filter(evidence_rank__lte=EVIDENCE_ATTEMPTS_PER_SENTENCE)
        .values("pk")
    )
    rows = (
        AttemptPhone.objects.filter(word__attempt_id__in=recent)
        .order_by()
        .values(
            "expected",
            "word__attempt_id",
            "word__attempt__unit__revision__reading_text_id",
            "word__attempt__unit__position",
        )
        .annotate(
            assessed=Count("pk"),
            flagged=Count("pk", filter=Q(acceptance_probability__lt=REVIEW_ACCEPTANCE_THRESHOLD)),
        )
    )
    evidence: dict[str, _Evidence] = {}
    for row in rows:
        sample = evidence.setdefault(row["expected"], _Evidence())
        sample.assessed += row["assessed"]
        sample.flagged += row["flagged"]
        if row["flagged"]:
            sample.flagged_attempts += 1
            sample.flagged_sentences.add(
                (
                    row["word__attempt__unit__revision__reading_text_id"],
                    row["word__attempt__unit__position"],
                )
            )

    ranked = sorted(
        evidence.items(),
        key=lambda item: (
            -Fraction(item[1].flagged, item[1].assessed),
            -item[1].flagged_attempts,
            item[0],
        ),
    )
    published = current_revisions().select_related("reading_text")
    for sound, sample in ranked:
        if (
            sample.flagged_attempts < MIN_FLAGGED_ATTEMPTS
            or len(sample.flagged_sentences) < MIN_DISTINCT_SENTENCES
        ):
            continue
        drill = (
            published.filter(target_sounds__contains=[sound])
            .annotate(unit_count=Count("units"))
            .order_by("-unit_count", "title", "pk")
            .first()
        )
        if drill is not None:
            return Drill(
                slug=drill.reading_text.slug,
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
            ).select_related("unit__revision")[:12]
        )
        if recent:
            trends.append(
                ScoreTrend(
                    position=recent[0].unit.position,
                    attempts=[history_item(attempt) for attempt in reversed(recent)],
                )
            )
    return trends


def recommendation_for(attempts: QuerySet[Attempt], *, now: datetime) -> Drill | None:
    latest_version = attempts.values_list("scoring_version", flat=True).first()
    if latest_version is None:
        return None
    return _recommend(
        attempts.filter(created_at__gte=now - timedelta(days=EVIDENCE_DAYS)), latest_version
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
