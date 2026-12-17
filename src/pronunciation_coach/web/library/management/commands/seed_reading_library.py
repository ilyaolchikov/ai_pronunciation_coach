from django.core.management.base import BaseCommand
from django.db import transaction

from pronunciation_coach.prompts import Reading, load_catalogue
from pronunciation_coach.web.library.models import PracticeUnit, ReadingText
from pronunciation_coach.web.library.services import publish_reading


@transaction.atomic
def _seed_text(entry: Reading) -> bool:
    reading, created = ReadingText.objects.get_or_create(
        slug=entry.slug,
        defaults={
            "title": entry.title,
            "difficulty": entry.difficulty,
            "target_sounds": entry.target_sounds,
        },
    )
    if not created:
        return False
    PracticeUnit.objects.bulk_create(
        PracticeUnit(reading_text=reading, position=position, text=text)
        for position, text in enumerate(entry.lines, 1)
    )
    publish_reading(reading)
    return True


class Command(BaseCommand):
    help = "Publish the bundled reading catalogue, skipping existing slugs."

    def handle(self, *args: object, **options: object) -> None:
        created = sum(_seed_text(reading) for reading in load_catalogue().readings)
        self.stdout.write(self.style.SUCCESS(f"Published {created} new reading texts."))
