from django.core.management.base import BaseCommand
from django.db import transaction

from pronunciation_coach.prompts import load_prompts
from pronunciation_coach.web.library.models import (
    Difficulty,
    PracticeUnit,
    ReadingRevision,
    ReadingText,
)
from pronunciation_coach.web.library.services import publish_revision

CATALOGUE_TARGETS: dict[str, list[str]] = {
    "thought-about-it": ["θ"],
    "she-sells-seashells": ["s", "ʃ"],
    "three-free-throws": ["θ", "f", "ɹ"],
    "think-about-it": ["θ"],
    "turn-right-here": ["ɹ"],
    "the-weather-is-warm-today": ["ð", "w"],
    "please-open-the-blue-door": ["l", "ɹ"],
    "fresh-fish-swim-fast": ["f", "ʃ"],
    "the-red-light-is-bright": ["ɹ", "l"],
    "she-chose-cheap-chairs": ["ʃ", "tʃ"],
    "very-brave-people-vote": ["v", "b"],
    "peter-packed-paper-bags": ["p", "b"],
    "good-kids-can-cook": ["ɡ", "k"],  # noqa: RUF001
    "jane-enjoys-orange-juice": ["dʒ"],
    "those-three-brothers-think": ["θ", "ð"],
    "new-yellow-jacket": ["j", "dʒ"],
    "birds-near-the-river": ["ɹ"],
    "bring-three-clean-glasses": ["θ", "ɹ", "l"],
    "measure-the-blue-boxes": ["ʒ", "z"],
    "child-found-five-coins": ["tʃ", "f"],
    "open-the-window-gently": ["w", "dʒ"],
    "train-came-early": ["ɹ"],
    "short-letter-yesterday": ["ʃ", "ɹ"],
}

DRILLS = (
    (
        "th-at-the-market",
        "At the market",
        ["θ", "ð"],
        (
            "Three friends walked to the market.",
            "They bought thick slices of bread.",
            "On the way home, they thanked the baker.",
        ),
    ),
    (
        "r-and-l-by-the-lake",
        "By the lake",
        ["ɹ", "l"],
        (
            "Riley left a red umbrella by the lake.",
            "A little rabbit ran along the trail.",
            "They returned before the rain arrived.",
        ),
    ),
    (
        "sh-and-ch-in-the-kitchen",
        "In the kitchen",
        ["ʃ", "tʃ"],
        (
            "She chose fresh peaches for lunch.",
            "Charlie washed the dishes.",
            "They shared a slice of peach pie.",
        ),
    ),
)


@transaction.atomic
def _seed_text(
    slug: str, title: str, difficulty: Difficulty, sounds: list[str], lines: tuple[str, ...]
) -> bool:
    reading_text, created = ReadingText.objects.get_or_create(slug=slug)
    if not created:
        return False
    revision = ReadingRevision.objects.create(
        reading_text=reading_text,
        number=1,
        title=title,
        difficulty=difficulty,
        target_sounds=sounds,
    )
    PracticeUnit.objects.bulk_create(
        PracticeUnit(revision=revision, position=position, text=text)
        for position, text in enumerate(lines, 1)
    )
    publish_revision(revision)
    return True


class Command(BaseCommand):
    help = "Publish the bundled reading catalogue and drills, skipping existing slugs."

    def handle(self, *args: object, **options: object) -> None:
        created = 0
        for prompt in load_prompts():
            difficulty = Difficulty.BEGINNER if len(prompt.words) <= 6 else Difficulty.INTERMEDIATE
            created += _seed_text(
                prompt.id,
                prompt.text,
                difficulty,
                CATALOGUE_TARGETS.get(prompt.id, []),
                (prompt.text,),
            )
        for slug, title, sounds, lines in DRILLS:
            created += _seed_text(slug, title, Difficulty.INTERMEDIATE, sounds, lines)
        self.stdout.write(self.style.SUCCESS(f"Published {created} new reading texts."))
