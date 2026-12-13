# pyright: reportUnknownMemberType=false

from io import BytesIO

import numpy as np
import pytest
import soundfile as sf

from pronunciation_coach.audio import detect_speech_region, load_audio, normalize_audio
from pronunciation_coach.errors import CoachError, ErrorCode


def test_loads_stereo_wav_and_resamples_to_16khz() -> None:
    sample_rate = 48_000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    mono = np.sin(2 * np.pi * 220 * time).astype(np.float32)
    stereo = np.column_stack((mono, mono * 0.5))
    output = BytesIO()
    sf.write(output, stereo, sample_rate, format="WAV")

    result = load_audio(output.getvalue())

    assert result.samples.dtype == np.float32
    assert result.samples.shape == (16_000,)
    assert result.metadata.duration_ms == 1000
    assert result.metadata.input_channels == 2
    assert result.metadata.input_sample_rate_hz == 48_000
    assert result.metadata.analysis_sample_rate_hz == 16_000


def test_reports_clipping_before_downmix() -> None:
    samples = np.broadcast_to(np.array([1.0, 0.0], dtype=np.float32), (16_000, 2))

    result = normalize_audio(samples, 16_000)

    assert result.metadata.clipped_sample_ratio == 0.5


def test_scales_integer_pcm_before_analysis() -> None:
    samples = np.full(8_000, 16_384, dtype=np.int16)

    result = normalize_audio(samples, 16_000)

    assert np.allclose(result.samples, 0.5)
    assert result.metadata.clipped_sample_ratio == 0.0


@pytest.mark.parametrize(
    ("sample_count", "expected_code"),
    [
        (3_999, ErrorCode.AUDIO_TOO_SHORT),
        (240_001, ErrorCode.AUDIO_TOO_LONG),
    ],
)
def test_rejects_duration_outside_bounds(sample_count: int, expected_code: ErrorCode) -> None:
    with pytest.raises(CoachError) as captured:
        normalize_audio(np.zeros(sample_count, dtype=np.float32), 16_000)

    assert captured.value.code is expected_code


def test_rejects_non_finite_samples() -> None:
    samples = np.zeros(16_000, dtype=np.float32)
    samples[0] = np.nan

    with pytest.raises(CoachError) as captured:
        normalize_audio(samples, 16_000)

    assert captured.value.code is ErrorCode.AUDIO_INVALID


def test_detects_a_bounded_speech_region() -> None:
    samples = np.zeros(16_000, dtype=np.float32)
    time = np.arange(4_800, dtype=np.float32) / 16_000
    samples[3_200:8_000] = 0.2 * np.sin(2 * np.pi * 220 * time)

    result = detect_speech_region(normalize_audio(samples, 16_000))

    assert result.metadata.speech_region is not None
    assert 140 <= result.metadata.speech_region.start_ms <= 210
    assert 490 <= result.metadata.speech_region.end_ms <= 560
