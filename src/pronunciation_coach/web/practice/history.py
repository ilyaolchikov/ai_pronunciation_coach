from datetime import datetime

from ninja import Schema

from pronunciation_coach.web.accounts.models import User
from pronunciation_coach.web.practice.models import Attempt


class HistoryItem(Schema):
    id: int
    unit_id: int
    title: str
    text: str
    revision: int
    score: float
    created_at: datetime


def history_item(attempt: Attempt) -> HistoryItem:
    return HistoryItem(
        id=attempt.pk,
        unit_id=attempt.unit_id,
        title=attempt.unit.revision.title,
        text=attempt.unit.text,
        revision=attempt.unit.revision.number,
        score=attempt.score,
        created_at=attempt.created_at,
    )


def history_for(user: User, limit: int = 20) -> list[HistoryItem]:
    attempts = Attempt.objects.filter(user=user).select_related("unit__revision")
    return [history_item(attempt) for attempt in attempts[:limit]]
