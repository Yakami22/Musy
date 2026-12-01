from pathlib import Path

import numpy as np
import pytest

from musy.chords import Chord, _merge_short
from musy.server import _resolve


def test_file_api_only_serves_known_names(tmp_path: Path):
    assert _resolve(tmp_path, "tab.txt") == tmp_path / "tab.txt"
    assert _resolve(tmp_path, "track_guitar.mp3") == tmp_path / "track_guitar.mp3"
    assert _resolve(tmp_path, "stem_drums.wav") == tmp_path / "stems" / "drums.wav"
    for bad in ("../notes.json", "track_secret.mp3", "stem_../../x.wav", "mix.wav", "upload.mp3"):
        assert _resolve(tmp_path, bad) is None


def test_short_chords_fold_into_longer_neighbour():
    chords = [Chord(0, 4, "Cm7"), Chord(4, 4.5, "Eb7"), Chord(4.5, 8, "Cm7"), Chord(8, 12, "F7")]
    merged = _merge_short(chords, min_len=1.0)
    assert [(c.start, c.end, c.label) for c in merged] == [(0, 8, "Cm7"), (8, 12, "F7")]


def test_tuning_is_detected_and_corrected(tmp_path: Path):
    sf = pytest.importorskip("soundfile")
    from musy.transcribe import estimate_tuning, retuned_copy

    sr = 22050
    t = np.arange(sr * 2) / sr
    f = 440 * 2 ** (0.3 / 12)  # A4, 30 cents sharp
    sf.write(tmp_path / "sharp.wav", 0.3 * np.sin(2 * np.pi * f * t), sr)
    cents = estimate_tuning(tmp_path / "sharp.wav")
    assert 20 < cents < 40
    factor = retuned_copy(tmp_path / "sharp.wav", cents, tmp_path / "fixed.wav")
    assert factor > 1  # a sharp recording gets slowed (lowered) to A440
    assert abs(estimate_tuning(tmp_path / "fixed.wav")) < 12
