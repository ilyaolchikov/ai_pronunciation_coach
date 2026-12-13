from pathlib import Path
from zipfile import ZipFile

from pronunciation_coach.l2arctic import (
    SPEAKER_BY_ID,
    iter_l2arctic_utterances,
    load_l2arctic_manifest,
    parse_textgrid,
)

TEXTGRID = """File type = "ooTextFile"
Object class = "TextGrid"

item [1]:
    class = "IntervalTier"
    name = "words"
    intervals [1]:
        xmin = 0
        xmax = 0.5
        text = "three"
item [2]:
    class = "IntervalTier"
    name = "phones"
    intervals [1]:
        xmin = 0
        xmax = 0.2
        text = "TH, F, S"
    intervals [2]:
        xmin = 0.2
        xmax = 0.3
        text = "R"
    intervals [3]:
        xmin = 0.3
        xmax = 0.5
        text = "IY1"
"""


def test_frozen_manifest_uses_balanced_disjoint_partitions() -> None:
    manifest = load_l2arctic_manifest(Path("benchmarks/manifests/l2arctic-speakers-v1.json"))
    train = manifest.speakers_for("train")
    development = manifest.speakers_for("development")
    final_test = manifest.speakers_for("final-test")

    assert (len(train), len(development), len(final_test)) == (12, 6, 6)
    all_speakers = train + development + final_test
    assert set(all_speakers) == set(SPEAKER_BY_ID)


def test_textgrid_parser_retains_only_requested_tiers() -> None:
    tiers = parse_textgrid(TEXTGRID)

    assert tuple(tiers) == ("words", "phones")
    assert tiers["words"][0].text == "three"
    assert tiers["phones"][0].text == "TH, F, S"


def test_zip_loader_parses_explicit_substitution(tmp_path: Path) -> None:
    archive_path = tmp_path / "ABA.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("ABA/annotation/arctic_a0001.TextGrid", TEXTGRID)
        archive.writestr("ABA/transcript/arctic_a0001.txt", "Three")
        archive.writestr("ABA/wav/arctic_a0001.wav", b"fixture audio")

    utterance = next(iter_l2arctic_utterances(tmp_path, ("ABA",)))

    assert utterance.words == ("three",)
    assert utterance.audio_bytes == b"fixture audio"
    assert utterance.phones[0].error_type == "substitution"
    assert utterance.phones[0].word_index == 0
