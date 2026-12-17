from datetime import timedelta
from typing import NamedTuple
from uuid import UUID

from django.db import transaction

from pronunciation_coach.pronunciada_analysis import REVIEW_ACCEPTANCE_THRESHOLD
from pronunciation_coach.schemas import AnalysisResult
from pronunciation_coach.web.accounts.models import User
from pronunciation_coach.web.library.models import PracticeUnit
from pronunciation_coach.web.practice.models import (
    SOUND_EVIDENCE_DAYS,
    Attempt,
    AttemptSoundEvidence,
    SoundTally,
)


class SavedAttempt(NamedTuple):
    attempt: Attempt
    created: bool = False
    previous_score: float | None = None


def find_attempt(user: User, submission_id: UUID) -> Attempt | None:
    return Attempt.objects.filter(user=user, submission_id=submission_id).first()


def scoring_version(result: AnalysisResult) -> str:
    model = result.model
    policy = result.scoring
    return (
        f"{model.backend}:{model.version}:{model.acoustic_model}:{model.precision}:"
        f"{policy.policy}:{policy.strictness}:{policy.review_below}:{policy.warning_below}"
    )


@transaction.atomic
def save_attempt(
    user: User, unit: PracticeUnit, submission_id: UUID, result: AnalysisResult
) -> SavedAttempt | None:
    # Serialize writes for this learner, including retries and overlapping account deletion.
    if not User.objects.select_for_update().filter(pk=user.pk).exists():
        return None
    existing = find_attempt(user, submission_id)
    if existing is not None:
        return SavedAttempt(existing)

    version = scoring_version(result)
    previous_score = (
        Attempt.objects.filter(user=user, unit=unit, scoring_version=version)
        .values_list("score", flat=True)
        .first()
    )
    attempt = Attempt.objects.create(
        user=user,
        unit=unit,
        submission_id=submission_id,
        scoring_version=version,
        score=result.sentence.practice_score,
        tip=result.coaching[0].text if result.coaching else None,
    )
    sound_counts: dict[str, SoundTally] = {}
    for word in result.words:
        for phone in word.phones:
            counts = sound_counts.setdefault(phone.expected, {"assessed": 0, "flagged": 0})
            counts["assessed"] += 1
            counts["flagged"] += int(phone.acceptance_probability < REVIEW_ACCEPTANCE_THRESHOLD)
    AttemptSoundEvidence.objects.create(
        attempt=attempt,
        sound_counts=sound_counts,
        expires_at=attempt.created_at + timedelta(days=SOUND_EVIDENCE_DAYS),
    )
    return SavedAttempt(attempt, created=True, previous_score=previous_score)
