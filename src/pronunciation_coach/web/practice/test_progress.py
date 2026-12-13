from datetime import UTC, datetime, timedelta
from unittest.mock import patch
from uuid import uuid4

from django.test import TestCase, override_settings

from pronunciation_coach.web.accounts.models import Profile, User
from pronunciation_coach.web.library.models import PracticeUnit, ReadingRevision, ReadingText
from pronunciation_coach.web.library.services import copy_published_revision, publish_revision
from pronunciation_coach.web.practice.models import Attempt, AttemptPhone, AttemptWord

NOW = datetime(2026, 11, 23, 15, tzinfo=UTC)
URL = "/api/practice/progress"


@override_settings(ALLOWED_HOSTS=["testserver"])
class ProgressTests(TestCase):
    def setUp(self) -> None:
        self.user = User.objects.create_user(username="learner")
        self.other = User.objects.create_user(username="another-learner")
        self.text = ReadingText.objects.create(slug="throws")
        self.revision = ReadingRevision.objects.create(
            reading_text=self.text, number=1, title="Throwing practice", difficulty="beginner"
        )
        self.first = PracticeUnit.objects.create(
            revision=self.revision, position=1, text="Three free throws."
        )
        self.second = PracticeUnit.objects.create(
            revision=self.revision, position=2, text="Think about it."
        )
        publish_revision(self.revision)
        self.revision.refresh_from_db()
        clock = patch("pronunciation_coach.web.practice.progress.timezone.now", return_value=NOW)
        self.addCleanup(clock.stop)
        clock.start()

    def _attempt(
        self,
        unit: PracticeUnit,
        *,
        at: datetime = NOW,
        score: float = 7,
        version: str = "test-v1",
        phones: tuple[tuple[str, float], ...] = (),
        user: User | None = None,
    ) -> Attempt:
        attempt = Attempt.objects.create(
            user=user or self.user,
            unit=unit,
            submission_id=uuid4(),
            scoring_version=version,
            score=score,
        )
        Attempt.objects.filter(pk=attempt.pk).update(created_at=at)
        if phones:
            word = AttemptWord.objects.create(
                attempt=attempt,
                position=1,
                text="Three",
                status="review",
            )
            AttemptPhone.objects.bulk_create(
                AttemptPhone(
                    word=word, position=index, expected=sound, acceptance_probability=value
                )
                for index, (sound, value) in enumerate(phones, 1)
            )
        return attempt

    def _drill(self, *, publish: bool = True, sounds: tuple[str, ...] = ("θ",)) -> None:
        text = ReadingText.objects.create(slug="th-drill")
        revision = ReadingRevision.objects.create(
            reading_text=text,
            number=1,
            title="Practice the TH sound",
            difficulty="beginner",
            target_sounds=list(sounds),
        )
        PracticeUnit.objects.create(revision=revision, position=1, text="Think it through.")
        if publish:
            publish_revision(revision)

    def test_week_uses_profile_timezone_and_trends_keep_series_separate(self) -> None:
        Profile.objects.create(user=self.user, timezone="Europe/Belgrade", weekly_goal=3)
        local_midnight = datetime(2026, 11, 22, 23, tzinfo=UTC)
        older = self._attempt(self.first, at=local_midnight - timedelta(microseconds=1), score=5)
        monday = self._attempt(self.first, at=local_midnight, score=6)
        revised = copy_published_revision(self.revision)
        publish_revision(revised)
        updated_unit = PracticeUnit.objects.get(revision=revised, position=1)
        self._attempt(updated_unit)
        self._attempt(self.first, version="test-v2")
        self._attempt(self.first, user=self.other)

        self.assertEqual(self.client.get(URL).status_code, 401)
        self.client.force_login(self.user)
        response = self.client.get(URL)
        self.assertIn("no-store", response.headers["Cache-Control"])
        data = response.json()
        self.assertEqual(data["timezone"], "Europe/Belgrade")
        self.assertEqual(data["week"]["goal_days"], 3)
        self.assertEqual(data["week"]["practiced_days"], 1)
        self.assertEqual(data["week"]["days"][0], {"date": "2026-11-23", "attempts": 3})
        self.assertEqual(len(data["week"]["days"]), 7)
        self.assertEqual(len(data["recent_attempts"]), 4)
        self.assertEqual(len(data["trends"]), 1)
        trend = data["trends"][0]["attempts"]
        self.assertEqual([point["id"] for point in trend], [older.pk, monday.pk])
        self.assertEqual([point["score"] for point in trend], [5, 6])
        self.assertIsNone(data["recommendation"])

    def test_drill_ranks_sounds_by_flagged_rate_in_recent_attempts(self) -> None:
        self._drill(sounds=("θ", "s"))
        self._attempt(self.first, phones=(("θ", 0.9), ("θ", 0.9)), at=NOW - timedelta(days=3))
        self._attempt(
            self.first,
            phones=(("θ", 0.2), ("θ", 0.8), ("s", 0.2), ("s", 0.3), ("s", 0.9)),
            at=NOW - timedelta(days=2),
        )
        self._attempt(
            self.first, phones=(("θ", 0.4), ("s", 0.2), ("s", 0.9)), at=NOW - timedelta(days=1)
        )
        self._attempt(
            self.second,
            phones=(("θ", 0.3), ("θ", 0.9), ("s", 0.2), ("s", 0.9), ("s", 0.9)),
        )
        self.client.force_login(self.user)

        # The recent flagged rates are 3/5 for θ and 4/8 for s.
        drill = self.client.get(URL).json()["recommendation"]
        self.assertEqual(
            drill,
            {
                "slug": "th-drill",
                "title": "Practice the TH sound",
                "sound": "θ",
                "flagged_attempts": 3,
                "distinct_sentences": 2,
            },
        )

    def test_repeated_same_sentence_and_incompatible_versions_do_not_qualify(self) -> None:
        self._drill()
        revised = copy_published_revision(self.revision)
        publish_revision(revised)
        updated_unit = PracticeUnit.objects.get(revision=revised, position=1)
        self._attempt(self.first, phones=(("θ", 0.2), ("θ", 0.2)))
        self._attempt(self.first, phones=(("θ", 0.2),))
        self._attempt(updated_unit, phones=(("θ", 0.2),))
        self._attempt(
            self.second, phones=(("θ", 0.2),), version="test-old", at=NOW - timedelta(days=1)
        )
        self._attempt(self.second, phones=(("θ", 0.2),), at=NOW - timedelta(days=31))
        self._attempt(self.second, phones=(("θ", 0.2),), user=self.other)
        self.client.force_login(self.user)
        self.assertIsNone(self.client.get(URL).json()["recommendation"])

    def test_draft_only_target_is_not_recommended(self) -> None:
        self._drill(publish=False)
        for unit in (self.first, self.first, self.second):
            self._attempt(unit, phones=(("θ", 0.1),))
        self.client.force_login(self.user)
        self.assertIsNone(self.client.get(URL).json()["recommendation"])
