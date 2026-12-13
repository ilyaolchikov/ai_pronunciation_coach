from __future__ import annotations

from datetime import datetime
from typing import ClassVar

from django.contrib.postgres.fields import ArrayField
from django.core.exceptions import ValidationError
from django.core.validators import MinValueValidator, RegexValidator, URLValidator
from django.db import models

MAX_UNIT_WORDS = 30


def validate_unit(text: str) -> None:
    if not 1 <= len(text.split()) <= MAX_UNIT_WORDS:
        raise ValidationError(f"Enter between 1 and {MAX_UNIT_WORDS} words in each practice unit.")


class Difficulty(models.TextChoices):
    BEGINNER = "beginner", "Beginner"
    INTERMEDIATE = "intermediate", "Intermediate"
    ADVANCED = "advanced", "Advanced"


class ReadingText(models.Model):
    slug: models.SlugField[str, str] = models.SlugField(
        max_length=100,
        unique=True,
        validators=[
            RegexValidator(r"\A[a-z0-9]+(?:-[a-z0-9]+)*\Z", "Use lowercase words and hyphens.")
        ],
    )

    def __str__(self) -> str:
        return self.slug


class ReadingRevision(models.Model):
    reading_text_id: int
    reading_text: models.ForeignKey[ReadingText, ReadingText] = models.ForeignKey(
        ReadingText, on_delete=models.PROTECT, related_name="revisions"
    )
    number: models.PositiveIntegerField[int, int] = models.PositiveIntegerField(
        editable=False, validators=[MinValueValidator(1)]
    )
    title: models.CharField[str, str] = models.CharField(max_length=160)
    difficulty: models.CharField[str, str] = models.CharField(
        max_length=20, choices=Difficulty.choices
    )
    target_sounds: ArrayField[list[str], list[str]] = ArrayField(
        models.CharField(max_length=24),
        default=list,
        blank=True,
        help_text="Comma-separated IPA sounds, for example θ, ɹ.",
    )
    published_at: models.DateTimeField[datetime | None, datetime | None] = models.DateTimeField(
        null=True, editable=False
    )

    class Meta:
        constraints: ClassVar[list[models.BaseConstraint]] = [
            models.UniqueConstraint(
                fields=["reading_text", "number"], name="unique_reading_revision"
            ),
            models.CheckConstraint(
                condition=models.Q(number__gte=1), name="positive_reading_revision"
            ),
        ]

    def __str__(self) -> str:
        return f"{self.title} (r{self.number})"


class PracticeUnit(models.Model):
    revision: models.ForeignKey[ReadingRevision, ReadingRevision] = models.ForeignKey(
        ReadingRevision, on_delete=models.CASCADE, related_name="units"
    )
    position: models.PositiveIntegerField[int, int] = models.PositiveIntegerField(
        validators=[MinValueValidator(1)]
    )
    text: models.TextField[str, str] = models.TextField(max_length=500, validators=[validate_unit])
    reference_audio_url: models.URLField[str, str] = models.URLField(
        max_length=500, blank=True, validators=[URLValidator(schemes=["https"])]
    )

    class Meta:
        ordering: ClassVar[list[str]] = ["position"]
        constraints: ClassVar[list[models.BaseConstraint]] = [
            # Allow two admin inline rows to swap positions in one save.
            models.UniqueConstraint(
                fields=["revision", "position"],
                name="unique_unit_position",
                deferrable=models.Deferrable.DEFERRED,
            ),
            models.CheckConstraint(
                condition=models.Q(position__gte=1), name="positive_unit_position"
            ),
        ]
