"""Publish a reading and its sentences as a single immutable item."""

from django.core.exceptions import ValidationError
from django.db import transaction
from django.utils import timezone

from pronunciation_coach.web.library.models import PracticeUnit, ReadingText


@transaction.atomic
def publish_reading(reading: ReadingText) -> None:
    draft = ReadingText.objects.select_for_update().get(pk=reading.pk)
    if draft.published_at is not None:
        raise ValidationError("This reading is already published.")

    units = list(PracticeUnit.objects.filter(reading_text=draft))
    if not units or any(unit.position != index for index, unit in enumerate(units, 1)):
        raise ValidationError("Add practice units with consecutive positions starting at 1.")
    draft.full_clean()
    for unit in units:
        unit.full_clean()
    draft.published_at = timezone.now()
    draft.save(update_fields=["published_at"])
