from __future__ import annotations

from typing import ClassVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from django.contrib.auth.models import AbstractUser
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models

WEEKLY_GOAL_MAX = 7
DISPLAY_NAME_MAX = 80


def is_valid_timezone(value: str) -> bool:
    if not value or len(value) > 100:
        return False
    try:
        ZoneInfo(value)
    except (ValueError, ZoneInfoNotFoundError):
        return False
    return True


class User(AbstractUser):
    """Application user shared by django-allauth and Django Admin."""


class Profile(models.Model):
    user: models.OneToOneField[User, User] = models.OneToOneField(
        User, on_delete=models.CASCADE, related_name="profile"
    )
    display_name: models.CharField[str, str] = models.CharField(
        max_length=DISPLAY_NAME_MAX, blank=True
    )
    timezone: models.CharField[str, str] = models.CharField(max_length=100, default="UTC")
    weekly_goal: models.PositiveSmallIntegerField[int | None, int | None] = (
        models.PositiveSmallIntegerField(
            null=True,
            blank=True,
            validators=[MinValueValidator(1), MaxValueValidator(WEEKLY_GOAL_MAX)],
        )
    )

    class Meta:
        constraints: ClassVar[list[models.CheckConstraint]] = [
            models.CheckConstraint(
                condition=models.Q(weekly_goal__range=(1, WEEKLY_GOAL_MAX)),
                name="valid_weekly_practice_goal",
            )
        ]
