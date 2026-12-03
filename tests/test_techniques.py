"""Technique detection on synthesized guitar-like notes where the answer is known."""

from pathlib import Path

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")

from musy.techniques import detect  # noqa: E402
from musy.transcribe import Note  # noqa: E402

SR = 22050


def tone(midi_curve: np.ndarray, attack: bool = True, decay: float = 2.5) -> np.ndarray:
    """Harmonic tone following a per-sample MIDI pitch curve; `attack` adds a pick click."""
    f = 440 * 2 ** ((midi_curve - 69) / 12)
    ph = 2 * np.pi * np.cumsum(f) / SR
    t = np.arange(len(f)) / SR
    x = sum((0.8 ** k) * np.sin(k * ph) for k in range(1, 7)) * np.exp(-t * decay)
    if attack:  # a pick: ~15 ms of broadband noise, like a real plectrum transient
        rng = np.random.default_rng(0)
        n = int(0.015 * SR)
        x[:n] += rng.uniform(-1, 1, n) * 1.2 * np.exp(-np.arange(n) / (0.004 * SR))
    return x


def place(buf, sig, t):
    i = int(t * SR)
    buf[i:i + len(sig)] += sig[: len(buf) - i]


@pytest.fixture(scope="module")
def performance(tmp_path_factory):
    d = tmp_path_factory.mktemp("tech")
    buf = np.zeros(SR * 9)
    n = lambda sec: int(sec * SR)  # noqa: E731
    # 0.5 s  plain G3 (55)
    place(buf, tone(np.full(n(0.6), 55.0)), 0.5)
    # 1.5 s  A3 (57) bent up a whole step over 150 ms, held
    c = np.full(n(0.9), 57.0); r = n(0.15); c[n(0.1):n(0.1) + r] = np.linspace(57, 59, r); c[n(0.1) + r:] = 59
    place(buf, tone(c), 1.5)
    # 3.0 s  E4 (64) with 6 Hz, ±0.3 st vibrato
    t = np.arange(n(1.0)) / SR
    place(buf, tone(64 + 0.3 * np.sin(2 * np.pi * 6 * t) * (t > 0.15)), 3.0)
    # 4.5 s  slide into D4 (62) from 3 semitones below in 60 ms
    c = np.full(n(0.6), 62.0); c[:n(0.06)] = np.linspace(59, 62, n(0.06))
    place(buf, tone(c), 4.5)
    # 5.6 s  C4 (60) picked, 5.85 s hammer-on to D4 (62): the same string keeps vibrating,
    # only its pitch jumps (no new pick attack)
    c = np.full(n(0.75), 60.0); c[n(0.25):] = 62.0
    place(buf, tone(c, decay=1.5), 5.6)
    # 7.0 s  muted strum: a short noisy burst, no pitch
    rng = np.random.default_rng(1)
    burst = rng.uniform(-1, 1, n(0.05)) * np.exp(-np.arange(n(0.05)) / (0.01 * SR)) * 1.5
    place(buf, burst, 7.0)
    path = d / "perf.wav"
    sf.write(path, buf / np.abs(buf).max() * 0.8, SR)
    notes = [Note(0.5, 1.05, 55, .8), Note(1.5, 2.35, 57, .8), Note(3.0, 3.95, 64, .8),
             Note(4.5, 5.05, 62, .8), Note(5.6, 5.84, 60, .8), Note(5.85, 6.3, 62, .8)]
    return {round(x.start, 2): x for x in detect(path, notes)}


def test_plain_note_has_no_technique(performance):
    n = performance[0.5]
    assert (n.bend, n.vibrato, n.slide_in, n.legato, n.dead) == (0.0, False, 0, "", False)


def test_bend(performance):
    n = performance[1.5]
    assert n.pitch == 57 and n.bend == pytest.approx(2.0, abs=0.5) and not n.vibrato


def test_vibrato(performance):
    n = performance[3.0]
    assert n.vibrato and n.bend == 0


def test_slide_in_from_below(performance):
    assert performance[4.5].slide_in == -1


def test_hammer_on(performance):
    assert performance[5.85].legato == "hammer"
    assert performance[5.6].legato == ""


def test_muted_strum(performance):
    dead = [n for n in performance.values() if n.dead]
    assert len(dead) == 1 and abs(dead[0].start - 7.0) < 0.05
