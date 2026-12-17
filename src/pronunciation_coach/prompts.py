"""Load the library catalogue and its single-sentence scoring prompts."""

from importlib.resources import files
from typing import Annotated, Literal

from pydantic import Field, ValidationError

from pronunciation_coach.errors import CoachError, ErrorCode
from pronunciation_coach.schemas import ContractModel, Prompt


class Reading(ContractModel):
    slug: str = Field(max_length=100, pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    title: str = Field(min_length=1, max_length=160)
    difficulty: Literal["beginner", "intermediate", "advanced"]
    target_sounds: list[Annotated[str, Field(min_length=1, max_length=24)]]
    lines: tuple[Annotated[str, Field(min_length=1, max_length=500)], ...] = Field(min_length=1)


class ReadingCatalogue(ContractModel):
    catalogue_version: int = Field(ge=1)
    locale: Literal["en-us"]
    readings: tuple[Reading, ...]


def load_catalogue() -> ReadingCatalogue:
    resource = files("pronunciation_coach.data").joinpath("readings.json")
    try:
        catalogue = ReadingCatalogue.model_validate_json(resource.read_bytes())
    except (OSError, ValidationError) as error:
        raise CoachError(ErrorCode.CATALOGUE_INVALID, "Prompt catalogue is invalid") from error

    slugs = {reading.slug for reading in catalogue.readings}
    if len(slugs) != len(catalogue.readings):
        raise CoachError(ErrorCode.CATALOGUE_INVALID, "Reading slugs must be unique")
    return catalogue


def load_prompts() -> tuple[Prompt, ...]:
    catalogue = load_catalogue()
    try:
        return tuple(
            Prompt(
                id=reading.slug,
                text=reading.lines[0],
                locale=catalogue.locale,
            )
            for reading in catalogue.readings
            if len(reading.lines) == 1
        )
    except ValidationError as error:
        raise CoachError(ErrorCode.CATALOGUE_INVALID, "Prompt catalogue is invalid") from error


def get_prompt(prompt_id: str, prompts: tuple[Prompt, ...] | None = None) -> Prompt:
    catalogue = load_prompts() if prompts is None else prompts
    for prompt in catalogue:
        if prompt.id == prompt_id:
            return prompt
    raise CoachError(ErrorCode.PROMPT_UNKNOWN, f"Unknown prompt: {prompt_id}")
