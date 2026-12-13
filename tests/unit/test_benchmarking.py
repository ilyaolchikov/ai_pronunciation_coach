from pathlib import Path
from unittest.mock import patch

import pytest

from pronunciation_coach.benchmark_cli import build_parser, main
from pronunciation_coach.benchmarking import file_sha256, load_heldout_manifest


def test_benchmark_cli_exposes_only_pronunciada_evaluations() -> None:
    parser = build_parser()

    performance = parser.parse_args(
        ["evaluate-performance", "--audio", "sample.wav", "--prompt", "thought-about-it"]
    )
    assert performance.command == "evaluate-performance"
    assert performance.output == Path("benchmark-data/performance-v1.json")
    corpora = parser.parse_args(["evaluate-corpora"])
    assert corpora.command == "evaluate-corpora"
    assert corpora.output == Path("benchmark-data/pronunciada-corpora-v1.json")
    assert corpora.speechocean_output == Path(
        "benchmark-data/pronunciada-speechocean-final-v1.json"
    )
    assert corpora.l2arctic_output == Path("benchmark-data/pronunciada-l2arctic-v1.json")
    with pytest.raises(SystemExit):
        parser.parse_args(["evaluate-ui-smoke"])
    with pytest.raises(SystemExit):
        parser.parse_args(["evaluate-corpora", "--precision", "fp32"])
    with pytest.raises(SystemExit):
        parser.parse_args(["obsolete-command"])


@pytest.mark.parametrize(
    ("command", "output_option"),
    [
        (
            ["evaluate-performance", "--audio", "sample.wav", "--prompt", "thought-about-it"],
            "--output",
        ),
        (["evaluate-corpora"], "--output"),
        (["evaluate-corpora"], "--speechocean-output"),
        (["evaluate-corpora"], "--l2arctic-output"),
    ],
)
def test_benchmark_rejects_existing_reports_before_scoring(
    command: list[str],
    output_option: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    report = tmp_path / "report.json"
    report.write_text("original report", encoding="utf-8")
    with (
        patch("pronunciation_coach.benchmark_cli.get_analyzer") as get_analyzer,
        patch("pronunciation_coach.benchmark_cli.measure_release_performance") as measure,
        pytest.raises(SystemExit) as exit_info,
    ):
        main([*command, output_option, str(report)])

    get_analyzer.assert_not_called()
    measure.assert_not_called()
    assert exit_info.value.code == 2
    assert f"Report already exists at {report}" in capsys.readouterr().err
    assert report.read_text(encoding="utf-8") == "original report"


def test_loads_the_pronunciada_speechocean_manifest() -> None:
    path = Path("benchmarks/manifests/final-test-v1.json")

    manifest = load_heldout_manifest(path)

    assert manifest.partition == "final-test"
    assert len(manifest.items) == 1_260
    assert len(file_sha256(path)) == 64


def test_rejects_an_incorrect_speaker_count(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(
        '{"version":1,"dataset_id":"x","dataset_revision":"x","split":"test",'
        '"partition":"final-test","selection_seed":1,"selection_algorithm":"x",'
        '"speaker_count":2,"items":[{"utterance_id":"one","speaker":"speaker",'
        '"age_group":"adult","gender":"m"}]}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="speaker_count"):
        load_heldout_manifest(path)
