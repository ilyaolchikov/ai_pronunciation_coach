"""Public, read-only access to published readings."""

from typing import Literal, cast

from django.db.models import Count, OuterRef, Subquery
from django.http import HttpRequest
from ninja import Router, Schema
from ninja.responses import Status

from pronunciation_coach.web.library.models import Difficulty, PracticeUnit, ReadingText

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


def _summary(reading: ReadingText, unit_count: int, first_unit_id: int | None) -> TextSummary:
    return TextSummary(
        slug=reading.slug,
        title=reading.title,
        difficulty=reading.difficulty,
        target_sounds=reading.target_sounds,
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
    published = ReadingText.objects.filter(published_at__isnull=False)
    target_sounds = sorted(
        {sound for sounds in published.values_list("target_sounds", flat=True) for sound in sounds}
    )
    first_unit = (
        PracticeUnit.objects.filter(reading_text_id=OuterRef("pk"))
        .order_by("position")
        .values("pk")[:1]
    )
    filtered = published.annotate(unit_count=Count("units"), first_unit_id=Subquery(first_unit))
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
                reading,
                cast(int, vars(reading)["unit_count"]),
                cast(int | None, vars(reading)["first_unit_id"]),
            )
            for reading in filtered.order_by("title", "slug")
        ],
        target_sounds=target_sounds,
    )


@router.get("/texts/{slug}", response={200: TextDetail, 404: NotFound})
def get_text(request: HttpRequest, slug: str) -> TextDetail | Status[NotFound]:
    reading = ReadingText.objects.filter(slug=slug, published_at__isnull=False).first()
    if reading is None:
        return Status(404, NotFound(message="This reading text is unavailable."))
    units = [
        Unit(
            id=unit.pk,
            position=unit.position,
            text=unit.text,
            reference_audio_url=unit.reference_audio_url or None,
        )
        for unit in PracticeUnit.objects.filter(reading_text=reading)
    ]
    return TextDetail(
        **_summary(reading, len(units), units[0].id if units else None).model_dump(), units=units
    )
