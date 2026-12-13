from pronunciation_coach.schemas import PhoneResult, WordResult, WordStatus


def test_word_result_serializes_for_the_audio_cli() -> None:
    word = WordResult(
        text="thought",
        status=WordStatus.REVIEW,
        acceptance_probability=0.3,
        phones=(PhoneResult(expected="θ", heard="f", acceptance_probability=0.2),),
    )

    assert word.model_dump(mode="json") == {
        "text": "thought",
        "status": "review",
        "acceptance_probability": 0.3,
        "phones": [{"expected": "θ", "heard": "f", "acceptance_probability": 0.2}],
    }
