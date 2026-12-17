from collections import Counter
from datetime import UTC, datetime, timedelta
from io import StringIO
from unittest.mock import patch
from uuid import uuid4

from django.core.management import call_command
from django.test import TestCase, override_settings

from pronunciation_coach.web.accounts.models import Profile, User
from pronunciation_coach.web.library.models import PracticeUnit, ReadingText
from pronunciation_coach.web.library.services import publish_reading
from pronunciation_coach.web.practice.models import (
    SOUND_EVIDENCE_DAYS,
    Attempt,
    AttemptSoundEvidence,
)

NOW = datetime(2026, 11, 23, 15, tzinfo=UTC)
URL = "/api/practice/progress"


@override_settings(ALLOWED_HOSTS=["testserver"])
class ProgressTests(TestCase):
    def setUp(self) -> None:
        self.user = User.objects.create_user(username="learner")
        self.other = User.objects.create_user(username="another-learner")
        self.text = ReadingText.objects.create(
            slug="throws", title="Throwing practice", difficulty="beginner"
        )
        self.first = PracticeUnit.objects.create(
            reading_text=self.text, position=1, text="Three free throws."
        )
        self.second = PracticeUnit.objects.create(
            reading_text=self.text, position=2, text="Think about it."
        )
        publish_reading(self.text)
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
            assessed = Counter(sound for sound, _ in phones)
            flagged = Counter(sound for sound, probability in phones if probability < 0.5)
            AttemptSoundEvidence.objects.create(
                attempt=attempt,
                sound_counts={
                    sound: {"assessed": count, "flagged": flagged[sound]}
                    for sound, count in assessed.items()
                },
                expires_at=at + timedelta(days=SOUND_EVIDENCE_DAYS),
            )
        return attempt

    def _drill(self, *, publish: bool = True, sounds: tuple[str, ...] = ("θ",)) -> None:
        reading = ReadingText.objects.create(
            slug="th-drill",
            title="Practice the TH sound",
            difficulty="beginner",
            target_sounds=list(sounds),
        )
        PracticeUnit.objects.create(reading_text=reading, position=1, text="Think it through.")
        if publish:
            publish_reading(reading)

    def test_week_uses_profile_timezone_and_trends_keep_series_separate(self) -> None:
        Profile.objects.create(user=self.user, timezone="Europe/Belgrade", weekly_goal=3)
        local_midnight = datetime(2026, 11, 22, 23, tzinfo=UTC)
        older = self._attempt(self.first, at=local_midnight - timedelta(microseconds=1), score=5)
        monday = self._attempt(self.first, at=local_midnight, score=6)
        self._attempt(self.second)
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
        self._attempt(self.first, phones=(("θ", 0.2), ("θ", 0.2)))
        self._attempt(self.first, phones=(("θ", 0.2),))
        self._attempt(self.first, phones=(("θ", 0.2),))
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

    def test_pruning_expired_evidence_keeps_attempts_and_boundary_evidence(self) -> None:
        old = NOW - timedelta(days=SOUND_EVIDENCE_DAYS, seconds=1)
        self._attempt(self.first, phones=(("θ", 0.1),), at=old)
        self._attempt(self.second, phones=(("θ", 0.1),), at=old)
        boundary = self._attempt(
            self.first, phones=(("θ", 0.1),), at=NOW - timedelta(days=SOUND_EVIDENCE_DAYS)
        )
        output = StringIO()
        call_command("prune_sound_evidence", dry_run=True, stdout=output)
        self.assertIn("Expired sound evidence rows: 2", output.getvalue())
        self.assertEqual(AttemptSoundEvidence.objects.count(), 3)
        call_command("prune_sound_evidence", batch_size=1, stdout=output)
        call_command("prune_sound_evidence", batch_size=1, stdout=output)
        self.assertEqual(Attempt.objects.count(), 3)
        self.assertEqual(
            list(AttemptSoundEvidence.objects.values_list("attempt_id", flat=True)), [boundary.pk]
        )
        self.assertIn("Deleted 0 expired sound evidence rows.", output.getvalue())
