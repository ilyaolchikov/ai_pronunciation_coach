from datetime import timedelta
from io import StringIO
from uuid import uuid4

from django.core.management import call_command
from django.test import TestCase, override_settings
from django.utils import timezone

from pronunciation_coach.web.accounts.models import User
from pronunciation_coach.web.library.models import PracticeUnit, ReadingRevision, ReadingText
from pronunciation_coach.web.library.services import copy_published_revision, publish_revision
from pronunciation_coach.web.practice.models import Attempt, AttemptPhone, AttemptWord

URL = "/api/practice/home"


@override_settings(ALLOWED_HOSTS=["testserver"])
class PracticeHomeTests(TestCase):
    @classmethod
    def setUpTestData(cls) -> None:
        call_command("seed_reading_library", stdout=StringIO())

    def _unit(self, slug: str, position: int = 1) -> PracticeUnit:
        return PracticeUnit.objects.get(revision__reading_text__slug=slug, position=position)

    def _attempt(
        self,
        user: User,
        unit: PracticeUnit,
        *,
        seconds_ago: int = 0,
        tip: str | None = None,
        flag: bool = False,
    ) -> None:
        attempt = Attempt.objects.create(
            user=user,
            unit=unit,
            submission_id=uuid4(),
            scoring_version="test-v1",
            score=6,
            tips=[tip] if tip else [],
        )
        Attempt.objects.filter(pk=attempt.pk).update(
            created_at=timezone.now() - timedelta(seconds=seconds_ago)
        )
        if flag:
            word = AttemptWord.objects.create(
                attempt=attempt,
                position=1,
                text="Three",
                status="review",
            )
            AttemptPhone.objects.create(
                word=word,
                position=1,
                expected="θ",
                acceptance_probability=0.3,
            )

    def test_starter_choices_are_public_distinct_and_use_published_units(self) -> None:
        greeting = ReadingRevision.objects.create(
            reading_text=ReadingText.objects.create(slug="hello"),
            number=1,
            title="Hello",
            difficulty="beginner",
            target_sounds=["h", "ɛ"],
        )
        example = PracticeUnit.objects.create(
            revision=greeting,
            position=1,
            text="Hello.",
            reference_audio_url="https://example.test/hello.wav",
        )
        publish_revision(greeting)
        text = ReadingText.objects.create(slug="draft-only")
        revision = ReadingRevision.objects.create(
            reading_text=text, number=1, title="Draft", difficulty="beginner"
        )
        unit = PracticeUnit.objects.create(revision=revision, position=1, text="Draft.")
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
                    "revision__difficulty", flat=True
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

    def test_personalized_mix_uses_single_sentences_and_exact_retry_revision(self) -> None:
        learner = User.objects.create_user(username="learner")
        for position in (1, 1, 2):
            self._attempt(learner, self._unit("th-at-the-market", position), flag=True)
        original = self._unit("open-the-window-gently")
        revised = copy_published_revision(original.revision)
        PracticeUnit.objects.filter(revision=revised, position=1).update(
            text="Open the window, please."
        )
        publish_revision(revised)
        another = self._unit("fresh-fish-swim-fast")
        self._attempt(learner, original, tip="Pay attention to the first sound.")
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
        self.assertEqual([choice["unit_id"] for choice in choices[5:7]], [another.pk, original.pk])
        self.assertEqual(choices[6]["tip"], "Pay attention to the first sound.")
        self.client.force_login(User.objects.create_user(username="another-learner"))
        self.assertIsNone(self.client.get(URL).json()["target_sound"])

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

    def test_exhausted_catalogue_uses_least_recently_practiced_sentences(self) -> None:
        learner = User.objects.create_user(username="returning-learner")
        units = list(PracticeUnit.objects.order_by("pk"))
        for position, unit in enumerate(units):
            self._attempt(learner, unit, seconds_ago=1000 - position)
        self.client.force_login(learner)
        choices = self.client.get(URL).json()["choices"]
        self.assertEqual(
            [choice["unit_id"] for choice in choices], [unit.pk for unit in units[:10]]
        )
        self.assertEqual({choice["kind"] for choice in choices}, {"review"})
