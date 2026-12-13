"""Public, read-only access to the latest published revision of each text."""

from typing import Literal, cast

from django.db.models import Count, OuterRef, Subquery
from django.http import HttpRequest
from ninja import Router, Schema
from ninja.responses import Status

from pronunciation_coach.web.library.models import Difficulty, PracticeUnit, ReadingRevision
from pronunciation_coach.web.library.services import current_revisions

router = Router()


class TextSummary(Schema):
    slug: str
    title: str
    difficulty: str
    target_sounds: list[str]
    unit_count: int
    first_unit_id: int | None


class Unit(Schema):
    id: int
    position: int
    text: str
    reference_audio_url: str | None


class TextDetail(TextSummary):
    units: list[Unit]


class LibraryList(Schema):
    texts: list[TextSummary]
    target_sounds: list[str]


class NotFound(Schema):
    message: str


def _summary(revision: ReadingRevision, unit_count: int, first_unit_id: int | None) -> TextSummary:
    return TextSummary(
        slug=revision.reading_text.slug,
        title=revision.title,
        difficulty=revision.difficulty,
        target_sounds=revision.target_sounds,
        unit_count=unit_count,
        first_unit_id=first_unit_id,
    )


@router.get("/texts", response=LibraryList)
def list_texts(
    request: HttpRequest,
    difficulty: Difficulty | None = None,
    length: Literal["sentence", "passage"] | None = None,
    target_sound: str | None = None,
) -> LibraryList:
    current = current_revisions()
    target_sounds = sorted(
        {sound for sounds in current.values_list("target_sounds", flat=True) for sound in sounds}
    )
    first_unit = (
        PracticeUnit.objects.filter(revision_id=OuterRef("pk"))
        .order_by("position")
        .values("pk")[:1]
    )
    filtered = current.select_related("reading_text").annotate(
        unit_count=Count("units"), first_unit_id=Subquery(first_unit)
    )
    if difficulty is not None:
        filtered = filtered.filter(difficulty=difficulty)
    if length == "sentence":
        filtered = filtered.filter(unit_count=1)
    elif length == "passage":
        filtered = filtered.filter(unit_count__gt=1)
    if target_sound:
        filtered = filtered.filter(target_sounds__contains=[target_sound])
    return LibraryList(
        texts=[
            _summary(
                revision,
                cast(int, vars(revision)["unit_count"]),
                cast(int | None, vars(revision)["first_unit_id"]),
            )
            for revision in filtered.order_by("title", "reading_text__slug")
        ],
        target_sounds=target_sounds,
    )


@router.get("/texts/{slug}", response={200: TextDetail, 404: NotFound})
def get_text(request: HttpRequest, slug: str) -> TextDetail | Status[NotFound]:
    revision = (
        current_revisions().select_related("reading_text").filter(reading_text__slug=slug).first()
    )
    if revision is None:
        return Status(404, NotFound(message="This reading text is unavailable."))
    units = [
        Unit(
            id=unit.pk,
            position=unit.position,
            text=unit.text,
            reference_audio_url=unit.reference_audio_url or None,
        )
        for unit in PracticeUnit.objects.filter(revision=revision)
    ]
    return TextDetail(
        **_summary(revision, len(units), units[0].id if units else None).model_dump(), units=units
    )
