from datetime import timedelta
from io import StringIO
from uuid import uuid4

from django.core.management import call_command
from django.db import connection
from django.test import TestCase, override_settings
from django.test.utils import CaptureQueriesContext
from django.utils import timezone

from pronunciation_coach.web.accounts.models import User
from pronunciation_coach.web.library.models import PracticeUnit, ReadingText
from pronunciation_coach.web.library.services import publish_reading
from pronunciation_coach.web.practice.home import practice_home_for
from pronunciation_coach.web.practice.models import (
    SOUND_EVIDENCE_DAYS,
    Attempt,
    AttemptSoundEvidence,
    SoundTally,
)

URL = "/api/practice/home"


@override_settings(ALLOWED_HOSTS=["testserver"])
class PracticeHomeTests(TestCase):
    @classmethod
    def setUpTestData(cls) -> None:
        call_command("seed_reading_library", stdout=StringIO())

    def _unit(self, slug: str, position: int = 1) -> PracticeUnit:
        return PracticeUnit.objects.get(reading_text__slug=slug, position=position)

    def _attempt(
        self,
        user: User,
        unit: PracticeUnit,
        *,
        seconds_ago: int = 0,
        tip: str | None = None,
        sound_counts: dict[str, SoundTally] | None = None,
    ) -> None:
        attempt = Attempt.objects.create(
            user=user,
            unit=unit,
            submission_id=uuid4(),
            scoring_version="test-v1",
            score=6,
            tip=tip,
        )
        created_at = timezone.now() - timedelta(seconds=seconds_ago)
        Attempt.objects.filter(pk=attempt.pk).update(created_at=created_at)
        if sound_counts:
            AttemptSoundEvidence.objects.create(
                attempt=attempt,
                sound_counts=sound_counts,
                expires_at=created_at + timedelta(days=SOUND_EVIDENCE_DAYS),
            )

    def test_starter_choices_are_public_distinct_and_use_published_units(self) -> None:
        greeting = ReadingText.objects.create(
            slug="hello",
            title="Hello",
            difficulty="beginner",
            target_sounds=["h", "ɛ"],
        )
        example = PracticeUnit.objects.create(
            reading_text=greeting,
            position=1,
            text="Hello.",
            reference_audio_url="https://example.test/hello.wav",
        )
        publish_reading(greeting)
        draft = ReadingText.objects.create(slug="draft-only", title="Draft", difficulty="beginner")
        unit = PracticeUnit.objects.create(reading_text=draft, position=1, text="Draft.")
        response = self.client.get(URL)
        self.assertEqual(response.status_code, 200)
        self.assertIn("no-store", response.headers["Cache-Control"])
        data = response.json()
        self.assertIsNone(data["target_sound"])
        choices = data["choices"]
        self.assertEqual(len(choices), 10)
        self.assertEqual(len({choice["text"] for choice in choices}), 10)
        self.assertEqual({choice["kind"] for choice in choices}, {"new"})
        self.assertEqual(set(choices[0]), {"unit_id", "text", "reference_audio_url", "kind", "tip"})
        unit_ids = {choice["unit_id"] for choice in choices}
        self.assertNotIn(unit.pk, unit_ids)
        self.assertEqual(
            set(
                PracticeUnit.objects.filter(pk__in=unit_ids).values_list(
                    "reading_text__difficulty", flat=True
                )
            ),
            {"beginner"},
        )
        self.assertEqual(
            {
                choice["unit_id"]: choice["reference_audio_url"]
                for choice in choices
                if choice["reference_audio_url"] is not None
            },
            {example.pk: example.reference_audio_url},
        )

    def test_personalized_mix_uses_single_sentences_and_retries_the_scored_unit(self) -> None:
        learner = User.objects.create_user(username="learner")
        for position in (1, 1, 2):
            self._attempt(
                learner,
                self._unit("th-at-the-market", position),
                sound_counts={"θ": {"assessed": 1, "flagged": 1}},
            )
        window = self._unit("open-the-window-gently")
        another = self._unit("fresh-fish-swim-fast")
        self._attempt(learner, window, tip="Pay attention to the first sound.")
        self._attempt(learner, another, tip="Try the last word slowly.")
        self.client.force_login(learner)
        data = self.client.get(URL).json()
        self.assertEqual(data["target_sound"], "θ")
        choices = data["choices"]
        self.assertEqual(
            [choice["kind"] for choice in choices], ["targeted"] * 5 + ["retry"] * 2 + ["new"] * 3
        )
        self.assertEqual(len({choice["text"] for choice in choices}), 10)
        self.assertNotIn(
            "Three friends walked to the market.", {choice["text"] for choice in choices[:5]}
        )
        self.assertEqual([choice["unit_id"] for choice in choices[5:7]], [another.pk, window.pk])
        self.assertEqual(choices[6]["tip"], "Pay attention to the first sound.")
        self.client.force_login(User.objects.create_user(username="another-learner"))
        self.assertIsNone(self.client.get(URL).json()["target_sound"])

    def test_home_skips_higher_ranked_sound_with_only_passage_drills(self) -> None:
        learner = User.objects.create_user(username="target-learner")
        passage_sound = "\N{LATIN LETTER GLOTTAL STOP}"
        passage = ReadingText.objects.create(
            slug="glottal-stop",
            title="Glottal stop practice",
            difficulty="beginner",
            target_sounds=[passage_sound],
        )
        first = PracticeUnit.objects.create(reading_text=passage, position=1, text="Uh-oh.")
        second = PracticeUnit.objects.create(reading_text=passage, position=2, text="Uh-uh.")
        publish_reading(passage)
        evidence: dict[str, SoundTally] = {
            passage_sound: {"assessed": 1, "flagged": 1},
            "s": {"assessed": 2, "flagged": 1},
        }
        for unit in (first, first, second):
            self._attempt(learner, unit, sound_counts=evidence)

        self.client.force_login(learner)
        home = self.client.get(URL).json()
        progress = self.client.get("/api/practice/progress").json()
        self.assertEqual(home["target_sound"], "s")
        self.assertEqual(home["choices"][0]["kind"], "targeted")
        self.assertEqual(progress["recommendation"]["sound"], passage_sound)

    def test_fresh_choices_use_preferred_difficulty_then_word_count_and_id(self) -> None:
        def publish(
            slug: str,
            text: str,
            *,
            difficulty: str = "advanced",
            sounds: list[str] | None = None,
        ) -> PracticeUnit:
            reading = ReadingText.objects.create(
                slug=slug,
                title=slug,
                difficulty=difficulty,
                target_sounds=sounds or [],
            )
            unit = PracticeUnit.objects.create(reading_text=reading, position=1, text=text)
            publish_reading(reading)
            return unit

        learner = User.objects.create_user(username="advanced-learner")
        publish("easier", "Go.", difficulty="beginner")
        self._attempt(learner, publish("already-practiced", "Done."))
        first = publish("duplicate-first", "Straße.")
        for number in range(12):
            publish(f"duplicate-{number}", " STRASSE.\u00a0")
        longer = publish("longer", "Look\u00a0over there.", sounds=["m", "n", "ŋ", "p"])
        second = publish("shorter-first", "Look here.")
        third = publish("shorter-second", "Try this.")
        rest = [publish(f"extra-{n}", f"Try this sentence number {n}.") for n in range(6)]

        with CaptureQueriesContext(connection) as queries:
            choices = practice_home_for(learner).choices
        self.assertEqual(
            [choice.unit_id for choice in choices],
            [unit.pk for unit in (first, second, third, longer, *rest)],
        )
        self.assertEqual({choice.kind for choice in choices}, {"new"})
        fresh_queries = [query["sql"] for query in queries if "regexp_count(" in query["sql"]]
        self.assertTrue(any("OFFSET" in sql for sql in fresh_queries))
        self.assertTrue(all("LIMIT" in sql for sql in fresh_queries))

    def test_retry_uses_tip_from_latest_attempt_only(self) -> None:
        learner = User.objects.create_user(username="returning-learner")
        clean = self._unit("open-the-window-gently")
        coached = self._unit("fresh-fish-swim-fast")
        self._attempt(learner, clean, seconds_ago=60, tip="An outdated tip.")
        self._attempt(learner, clean)
        self._attempt(learner, coached, seconds_ago=60, tip="An older tip.")
        self._attempt(learner, coached, tip="The latest tip.")

        self.client.force_login(learner)
        response = self.client.get(URL)
        self.assertEqual(response.status_code, 200)
        retries = [choice for choice in response.json()["choices"] if choice["kind"] == "retry"]
        self.assertEqual(
            [(choice["unit_id"], choice["tip"]) for choice in retries],
            [(coached.pk, "The latest tip.")],
        )

    def test_retry_pages_past_duplicate_sentences_to_fill_two_slots(self) -> None:
        learner = User.objects.create_user(username="retry-learner")
        other = self._unit("fresh-fish-swim-fast")
        self._attempt(learner, other, seconds_ago=60, tip="Try the last word slowly.")
        self._attempt(
            learner, self._unit("open-the-window-gently"), seconds_ago=90, tip="Listen again."
        )
        reading = ReadingText.objects.create(
            slug="repeated-retries",
            title="Repeated retries",
            difficulty="beginner",
        )
        units = PracticeUnit.objects.bulk_create(
            [
                PracticeUnit(reading_text=reading, position=position, text="Repeat this.")
                for position in range(1, 20)
            ]
            + [PracticeUnit(reading_text=reading, position=20, text=" REPEAT\u00a0THIS. ")]
        )
        publish_reading(reading)
        for unit in units:
            self._attempt(learner, unit, seconds_ago=20 - unit.position, tip="Take it slowly.")

        self.client.force_login(learner)
        choices = self.client.get(URL).json()["choices"]
        self.assertEqual(
            [(choice["unit_id"], choice["tip"]) for choice in choices if choice["kind"] == "retry"],
            [(units[-1].pk, "Take it slowly."), (other.pk, "Try the last word slowly.")],
        )

    def test_exhausted_catalogue_uses_least_recently_practiced_sentences(self) -> None:
        learner = User.objects.create_user(username="returning-learner")
        units = list(PracticeUnit.objects.order_by("pk"))
        for position, unit in enumerate(units):
            self._attempt(learner, unit, seconds_ago=1000 - position)
        self._attempt(learner, units[0])
        self.client.force_login(learner)
        choices = self.client.get(URL).json()["choices"]
        self.assertEqual(
            [choice["unit_id"] for choice in choices], [unit.pk for unit in units[1:11]]
        )
        self.assertEqual({choice["kind"] for choice in choices}, {"review"})
