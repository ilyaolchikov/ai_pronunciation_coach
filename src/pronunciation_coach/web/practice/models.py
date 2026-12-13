from __future__ import annotations

from datetime import datetime
from typing import ClassVar
from uuid import UUID

from django.conf import settings
from django.contrib.postgres.fields import ArrayField
from django.db import models

from pronunciation_coach.schemas import WordStatus
from pronunciation_coach.web.accounts.models import User
from pronunciation_coach.web.library.models import PracticeUnit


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
    previous_score: models.FloatField[float | None, float | None] = models.FloatField(null=True)
    accuracy: models.FloatField[float | None, float | None] = models.FloatField(null=True)
    fluency: models.FloatField[float | None, float | None] = models.FloatField(null=True)
    completeness: models.FloatField[float | None, float | None] = models.FloatField(null=True)
    tips: ArrayField[list[str], list[str]] = ArrayField(models.TextField(), default=list)
    issues: ArrayField[list[str], list[str]] = ArrayField(models.TextField(), default=list)

    class Meta:
        ordering: ClassVar[list[str]] = ["-created_at", "-pk"]
        constraints: ClassVar[list[models.BaseConstraint]] = [
            models.UniqueConstraint(fields=["user", "submission_id"], name="unique_user_submission")
        ]
        indexes: ClassVar[list[models.Index]] = [
            models.Index(fields=["user", "-created_at", "-id"], name="attempt_user_recent")
        ]


class AttemptWord(models.Model):
    attempt: models.ForeignKey[Attempt, Attempt] = models.ForeignKey(
        Attempt, on_delete=models.CASCADE
    )
    position: models.PositiveIntegerField[int, int] = models.PositiveIntegerField()
    text: models.TextField[str, str] = models.TextField()
    status: models.CharField[str, str] = models.CharField(
        max_length=24, choices=[(status.value, status.value) for status in WordStatus]
    )

    class Meta:
        ordering: ClassVar[list[str]] = ["position"]
        constraints: ClassVar[list[models.BaseConstraint]] = [
            models.UniqueConstraint(fields=["attempt", "position"], name="unique_attempt_word")
        ]


class AttemptPhone(models.Model):
    word: models.ForeignKey[AttemptWord, AttemptWord] = models.ForeignKey(
        AttemptWord, on_delete=models.CASCADE
    )
    position: models.PositiveIntegerField[int, int] = models.PositiveIntegerField()
    expected: models.TextField[str, str] = models.TextField()
    acceptance_probability: models.FloatField[float, float] = models.FloatField()

    class Meta:
        ordering: ClassVar[list[str]] = ["position"]
        constraints: ClassVar[list[models.BaseConstraint]] = [
            models.UniqueConstraint(fields=["word", "position"], name="unique_attempt_phone")
        ]
