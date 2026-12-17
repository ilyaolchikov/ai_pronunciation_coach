from __future__ import annotations

from io import BytesIO
from typing import TYPE_CHECKING
from unittest.mock import patch
from uuid import UUID, uuid4

import numpy as np
import soundfile as sf
from django.test import Client, TestCase, override_settings

from pronunciation_coach.config import MAX_AUDIO_BYTES
from pronunciation_coach.schemas import AnalysisResult
from pronunciation_coach.web.accounts.models import Profile, User
from pronunciation_coach.web.library.models import PracticeUnit, ReadingText
from pronunciation_coach.web.library.services import publish_reading
from pronunciation_coach.web.practice.models import Attempt, AttemptSoundEvidence

if TYPE_CHECKING:
    from django.test.client import _MonkeyPatchedWSGIResponse  # pyright: ignore[reportPrivateUsage]


def result(score: float = 8.0, *, unclear: bool = False, version: str = "1.1.0") -> AnalysisResult:
    return AnalysisResult.model_validate(
        {
            "prompt_id": "practice-text",
            "expected_text": "Three throws.",
            "audio": {
                "duration_ms": 1000,
                "input_sample_rate_hz": 16000,
                "analysis_sample_rate_hz": 16000,
                "input_channels": 1,
                "clipped_sample_ratio": 0,
            },
            "model": {
                "version": version,
                "acoustic_model": "fixture",
                "precision": "int8",
                "inference_ms": 1,
            },
            "scoring": {"strictness": 0.75, "review_below": 0.5, "warning_below": 0.8},
            "sentence": {"acceptance_probability": 0.8, "practice_score": score, "accuracy": 0.75},
            "words": [
                {
                    "text": "Three",
                    "status": "review",
                    "acceptance_probability": 0.4,
                    "playback": {"start_ms": 100, "end_ms": 450},
                    "phones": [
                        {"expected": "θ", "heard": "t", "acceptance_probability": 0.35},
                        {"expected": "ɹ", "acceptance_probability": 0.92},
                    ],
                },
                {
                    "text": "throws",
                    "status": "no_problem_detected",
                    "acceptance_probability": 0.9,
                    "phones": [{"expected": "θ", "acceptance_probability": 0.9}],
                },
            ],
            "coaching": [{"text": "Try /θ/ again."}, {"text": "Read the line slowly."}],
            "audio_quality": {
                "retry_recommended": unclear,
                "issues": ["Background noise."] if unclear else [],
            },
            "limitations": [],
        }
    )


def _recording(duration: float = 1.0, *, silent: bool = False) -> bytes:
    output = BytesIO()
    time = np.arange(round(16_000 * duration)) / 16_000
    audio = np.zeros_like(time) if silent else 0.2 * np.sin(2 * np.pi * 220 * time)
    sf.write(output, audio, 16_000, format="WAV")
    return output.getvalue()


@override_settings(ALLOWED_HOSTS=["testserver"])
class SavedPracticeTests(TestCase):
    def setUp(self) -> None:
        self.user = User.objects.create_user(username="first-learner")
        self.other = User.objects.create_user(username="second-learner")
        self.client = Client(enforce_csrf_checks=True)
        self.text = ReadingText.objects.create(
            slug="practice-text", title="Throwing practice", difficulty="beginner"
        )
        self.unit = PracticeUnit.objects.create(
            reading_text=self.text,
            position=1,
            text="Three throws.",
            reference_audio_url="https://example.test/throws.wav",
        )
        self.second_unit = PracticeUnit.objects.create(
            reading_text=self.text, position=2, text="Three more throws."
        )
        publish_reading(self.text)
        self.audio = _recording()

    def token(self) -> str:
        return str(self.client.get("/api/auth/config").json()["csrf_token"])

    def submit(
        self,
        submission_id: UUID,
        *,
        unit: PracticeUnit | None = None,
        csrf: bool = True,
        audio: bytes | None = None,
    ) -> _MonkeyPatchedWSGIResponse:
        target = unit or self.unit
        headers = {"X-Submission-ID": str(submission_id)}
        if csrf:
            headers["X-CSRFToken"] = self.token()
        return self.client.post(
            f"/api/practice/units/{target.pk}/attempts",
            self.audio if audio is None else audio,
            "application/octet-stream",
            headers=headers,
        )

    def test_invalid_upload_returns_guidance_before_inference(self) -> None:
        self.client.force_login(self.user)
        with patch("pronunciation_coach.web.api.get_analyzer") as analyzer:
            for audio, status, code in (
                (b"not audio", 415, "audio_decode_failed"),
                (_recording(0.1), 422, "audio_too_short"),
                (_recording(15.1), 422, "audio_too_long"),
                (_recording(silent=True), 422, "audio_silent"),
                (b"x" * (MAX_AUDIO_BYTES + 1), 413, "audio_file_too_large"),
            ):
                with self.subTest(code=code):
                    response = self.submit(uuid4(), audio=audio)
                    self.assertEqual(response.status_code, status)
                    problem = response.json()
                    self.assertEqual(problem["code"], code)
                    self.assertTrue(problem["message"])
            analyzer.assert_not_called()
        self.assertFalse(Attempt.objects.exists())

    def test_practice_returns_word_feedback_and_deduplicates_saved_scores(self) -> None:
        submission_id = uuid4()
        self.assertEqual(self.submit(submission_id).status_code, 401)
        self.client.force_login(self.user)
        self.assertEqual(self.submit(submission_id, csrf=False).status_code, 403)
        with patch("pronunciation_coach.web.api.get_analyzer") as analyzer:
            analyze = analyzer.return_value.analyze_text
            analyze.return_value = result()
            response = self.submit(submission_id)
            self.assertEqual(response.status_code, 200)
            duplicate = self.submit(submission_id)
            self.assertEqual(duplicate.status_code, 200)
            self.assertEqual(duplicate.json()["score"], response.json()["score"])
            self.assertEqual(duplicate.json()["words"], [])
            self.assertEqual(duplicate.json()["tips"], ["Try /θ/ again."])
            self.assertIsNone(duplicate.json()["metrics"]["accuracy"])
            self.assertEqual(self.submit(submission_id, unit=self.second_unit).status_code, 409)
            self.assertEqual(analyze.call_count, 1)
            self.assertEqual(analyze.call_args.args[0], self.unit.text)
        self.assertIn("no-store", response.headers["Cache-Control"])
        self.assertEqual(Attempt.objects.count(), 1)
        attempt = Attempt.objects.get(submission_id=submission_id)
        self.assertEqual(attempt.tip, "Try /θ/ again.")
        evidence = AttemptSoundEvidence.objects.get(attempt=attempt)
        self.assertEqual(
            evidence.sound_counts,
            {"θ": {"assessed": 2, "flagged": 1}, "ɹ": {"assessed": 1, "flagged": 0}},
        )
        data = response.json()
        self.assertEqual(data["tips"], ["Try /θ/ again.", "Read the line slowly."])
        self.assertEqual(data["metrics"]["accuracy"], 0.75)
        self.assertEqual(
            set(data),
            {
                "status",
                "score",
                "metrics",
                "words",
                "tips",
                "issues",
                "previous_score",
            },
        )
        self.assertEqual(
            data["words"],
            [
                {"text": "Three", "status": "review", "playback": {"start_ms": 100, "end_ms": 450}},
                {"text": "throws", "status": "no_problem_detected", "playback": None},
            ],
        )

        self.client.logout()
        self.assertEqual(self.client.get("/api/practice/history").status_code, 401)
        self.client.force_login(self.other)
        self.assertEqual(self.client.get("/api/practice/history").json(), [])
        self.client.force_login(self.user)
        self.assertEqual(self.client.get("/api/practice/history").json()[0]["id"], attempt.pk)

    def test_uses_existing_score_if_another_request_saves_during_scoring(self) -> None:
        self.client.force_login(self.user)
        submission_id = uuid4()

        def analyze(*args: object, **kwargs: object) -> AnalysisResult:
            Attempt.objects.create(
                user=self.user,
                unit=self.unit,
                submission_id=submission_id,
                scoring_version="fixture",
                score=7.0,
            )
            return result(9.0)

        with patch("pronunciation_coach.web.api.get_analyzer") as analyzer:
            analyzer.return_value.analyze_text.side_effect = analyze
            response = self.submit(submission_id)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["score"], 7.0)
        self.assertEqual(response.json()["words"], [])
        self.assertEqual(response.json()["tips"], [])
        self.assertEqual(Attempt.objects.count(), 1)

    def test_retry_comparison_respects_sentence_and_model_version(self) -> None:
        self.client.force_login(self.user)
        draft = ReadingText.objects.create(
            slug="new-throws", title="More throwing practice", difficulty="beginner"
        )
        new_unit = PracticeUnit.objects.create(reading_text=draft, position=1, text="Free throws.")
        with patch("pronunciation_coach.web.api.get_analyzer") as analyzer:
            analyze = analyzer.return_value.analyze_text
            analyze.return_value = result(7.5)
            self.assertEqual(self.submit(uuid4(), unit=new_unit).status_code, 404)
            self.assertEqual(self.client.get(f"/api/practice/units/{new_unit.pk}").status_code, 404)
            self.assertIsNone(self.submit(uuid4()).json()["previous_score"])
            analyze.return_value = result(8.0)
            self.assertEqual(self.submit(uuid4()).json()["previous_score"], 7.5)
            self.assertIsNone(self.submit(uuid4(), unit=self.second_unit).json()["previous_score"])
            publish_reading(draft)
            self.assertIsNone(self.submit(uuid4(), unit=new_unit).json()["previous_score"])
            analyze.return_value = result(9.0, version="future-version")
            self.assertIsNone(self.submit(uuid4()).json()["previous_score"])
        details = self.client.get(f"/api/practice/units/{self.unit.pk}").json()
        self.assertEqual(details["reference_audio_url"], "https://example.test/throws.wav")

    def test_unclear_recordings_stay_out_of_history_and_account_deletion_cascades(self) -> None:
        Profile.objects.create(user=self.user)
        self.client.force_login(self.user)
        with patch("pronunciation_coach.web.api.get_analyzer") as analyzer:
            analyze = analyzer.return_value.analyze_text
            analyze.return_value = result(unclear=True)
            retry = self.submit(uuid4())
            self.assertEqual(retry.status_code, 200)
            self.assertEqual(retry.json()["status"], "retry")
            self.assertEqual(set(retry.json()), {"status", "message", "issues"})
            self.assertFalse(Attempt.objects.exists())
            analyze.return_value = result()
            self.assertEqual(self.submit(uuid4()).status_code, 200)
        self.assertEqual(self.client.delete("/api/me").status_code, 403)
        delete = self.client.delete("/api/me", headers={"X-CSRFToken": self.token()})
        self.assertEqual(delete.status_code, 204)
        self.assertFalse(User.objects.filter(pk=self.user.pk).exists())
        self.assertFalse(Profile.objects.filter(user=self.user).exists())
        self.assertIs(self.client.get("/api/auth/config").json()["signed_in"], False)
        self.assertFalse(Attempt.objects.exists())
        self.assertFalse(AttemptSoundEvidence.objects.exists())
        self.assertTrue(PracticeUnit.objects.filter(pk=self.unit.pk).exists())
