"""Operations that serialize draft creation and publication per reading text."""

from django.core.exceptions import ValidationError
from django.db import transaction
from django.db.models import Max, OuterRef, QuerySet, Subquery
from django.utils import timezone

from pronunciation_coach.web.library.models import PracticeUnit, ReadingRevision, ReadingText


def current_revisions() -> QuerySet[ReadingRevision]:
    latest = ReadingRevision.objects.filter(
        reading_text_id=OuterRef("reading_text_id"), published_at__isnull=False
    ).order_by("-number")
    return ReadingRevision.objects.filter(pk=Subquery(latest.values("pk")[:1]))


def revisions_for_edit(reading_text_id: int) -> QuerySet[ReadingRevision]:
    ReadingText.objects.select_for_update().get(pk=reading_text_id)
    return ReadingRevision.objects.filter(reading_text_id=reading_text_id)


def next_revision_number(reading_text_id: int) -> int:
    last: int | None = revisions_for_edit(reading_text_id).aggregate(last=Max("number"))["last"]
    return (last or 0) + 1


@transaction.atomic
def publish_revision(revision: ReadingRevision) -> None:
    siblings = revisions_for_edit(revision.reading_text_id)
    draft = siblings.select_for_update().get(pk=revision.pk)
    if draft.published_at is not None:
        raise ValidationError("This revision is already published.")
    if siblings.filter(number__gt=draft.number, published_at__isnull=False).exists():
        raise ValidationError("A newer revision is already published. Create a new draft instead.")

    units = list(PracticeUnit.objects.filter(revision=draft))
    if not units or any(unit.position != index for index, unit in enumerate(units, 1)):
        raise ValidationError("Add practice units with consecutive positions starting at 1.")
    draft.full_clean()
    for unit in units:
        unit.full_clean()
    draft.published_at = timezone.now()
    draft.save(update_fields=["published_at"])


@transaction.atomic
def copy_published_revision(source: ReadingRevision) -> ReadingRevision:
    if source.published_at is None:
        raise ValidationError("Select a published revision to create an editable copy.")
    draft = ReadingRevision.objects.create(
        reading_text=source.reading_text,
        number=next_revision_number(source.reading_text_id),
        title=source.title,
        difficulty=source.difficulty,
        target_sounds=source.target_sounds,
    )
    PracticeUnit.objects.bulk_create(
        PracticeUnit(
            revision=draft,
            position=unit.position,
            text=unit.text,
            reference_audio_url=unit.reference_audio_url,
        )
        for unit in PracticeUnit.objects.filter(revision=source)
    )
    return draft
