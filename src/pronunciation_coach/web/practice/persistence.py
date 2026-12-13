from uuid import UUID

from django.db import transaction

from pronunciation_coach.schemas import AnalysisResult
from pronunciation_coach.web.accounts.models import User
from pronunciation_coach.web.library.models import PracticeUnit
from pronunciation_coach.web.practice.models import Attempt, AttemptPhone, AttemptWord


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
) -> Attempt | None:
    # Serialize writes for this learner, including retries and overlapping account deletion.
    if not User.objects.select_for_update().filter(pk=user.pk).exists():
        return None
    existing = find_attempt(user, submission_id)
    if existing is not None:
        return existing

    version = scoring_version(result)
    previous = Attempt.objects.filter(user=user, unit=unit, scoring_version=version).first()
    sentence = result.sentence
    attempt = Attempt.objects.create(
        user=user,
        unit=unit,
        submission_id=submission_id,
        scoring_version=version,
        score=sentence.practice_score,
        previous_score=previous.score if previous else None,
        accuracy=sentence.accuracy,
        fluency=sentence.fluency,
        completeness=sentence.completeness,
        tips=[tip.text for tip in result.coaching],
        issues=list(result.audio_quality.issues),
    )
    words = AttemptWord.objects.bulk_create(
        AttemptWord(
            attempt=attempt,
            position=position,
            text=word.text,
            status=word.status,
        )
        for position, word in enumerate(result.words, 1)
    )
    AttemptPhone.objects.bulk_create(
        AttemptPhone(
            word=saved,
            position=position,
            expected=phone.expected,
            acceptance_probability=phone.acceptance_probability,
        )
        for saved, word in zip(words, result.words, strict=True)
        for position, phone in enumerate(word.phones, 1)
    )
    return attempt
