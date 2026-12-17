from __future__ import annotations

from datetime import datetime
from typing import ClassVar, TypedDict
from uuid import UUID

from django.conf import settings
from django.db import models

from pronunciation_coach.web.accounts.models import User
from pronunciation_coach.web.library.models import PracticeUnit

SOUND_EVIDENCE_DAYS = 30


class SoundTally(TypedDict):
    assessed: int
    flagged: int


class Attempt(models.Model):
    unit_id: int
    user: models.ForeignKey[User, User] = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE
    )
    unit: models.ForeignKey[PracticeUnit, PracticeUnit] = models.ForeignKey(
        PracticeUnit, on_delete=models.PROTECT
    )
    submission_id: models.UUIDField[UUID, UUID] = models.UUIDField()
    created_at: models.DateTimeField[datetime, datetime] = models.DateTimeField(auto_now_add=True)
    scoring_version: models.CharField[str, str] = models.CharField(max_length=255)
    score: models.FloatField[float, float] = models.FloatField()
    tip: models.TextField[str | None, str | None] = models.TextField(null=True, blank=True)

    class Meta:
        ordering: ClassVar[list[str]] = ["-created_at", "-pk"]
        constraints: ClassVar[list[models.BaseConstraint]] = [
            models.UniqueConstraint(fields=["user", "submission_id"], name="unique_user_submission")
        ]
        indexes: ClassVar[list[models.Index]] = [
            models.Index(fields=["user", "-created_at", "-id"], name="attempt_user_recent")
        ]


class AttemptSoundEvidence(models.Model):
    attempt_id: int
    attempt: models.OneToOneField[Attempt, Attempt] = models.OneToOneField(
        Attempt, primary_key=True, on_delete=models.CASCADE
    )
    sound_counts: models.JSONField[dict[str, SoundTally], dict[str, SoundTally]] = (
        models.JSONField()
    )
    expires_at: models.DateTimeField[datetime, datetime] = models.DateTimeField(db_index=True)
