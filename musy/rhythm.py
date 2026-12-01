"""Beat and downbeat tracking.

Uses Beat This! (CPJKU, 2024) when installed: it tracks beats *and* downbeats, so
bar lines in the tab land on the real "one". Falls back to librosa (beats only).
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


@dataclass
class Rhythm:
    beats: np.ndarray        # beat times (s), regularized
    downbeat_phase: int      # index of the first beat that starts a bar
    beats_per_bar: int
    tempo: float             # median BPM
    source: str              # "beat_this" or "librosa"

    @property
    def downbeats(self) -> np.ndarray:
        return self.beats[self.downbeat_phase::self.beats_per_bar]


def regularize(beats: np.ndarray) -> np.ndarray:
    """Drop spurious extra beats (e.g. double-time detections in an intro) and fill gaps."""
    beats = np.asarray(sorted(beats), dtype=float)
    if len(beats) < 4:
        return beats
    period = float(np.median(np.diff(beats)))
    kept = [beats[0]]
    for b in beats[1:]:
        if b - kept[-1] >= 0.7 * period:
            kept.append(b)
    out = [kept[0]]
    for b in kept[1:]:
        gap = b - out[-1]
        n = int(round(gap / period))
        if n >= 2:  # missed beats: interpolate
            out.extend(out[-1] + gap * k / n for k in range(1, n))
        out.append(b)
    return np.array(out)


def _phase(beats: np.ndarray, downbeats: np.ndarray, bpb: int) -> int:
    if len(downbeats) == 0:
        return 0
    idx = [int(np.argmin(np.abs(beats - d))) for d in downbeats]
    counts = np.bincount([i % bpb for i in idx], minlength=bpb)
    return int(np.argmax(counts))


def _beats_per_bar(beats: np.ndarray, downbeats: np.ndarray) -> int:
    if len(downbeats) < 3:
        return 4
    idx = [int(np.argmin(np.abs(beats - d))) for d in downbeats]
    diffs = np.diff(idx)
    diffs = diffs[(diffs >= 2) & (diffs <= 7)]
    return int(np.bincount(diffs).argmax()) if len(diffs) else 4


@lru_cache(maxsize=1)
def _beat_this(device: str):
    from beat_this.inference import File2Beats
    return File2Beats(checkpoint_path="final0", device=device, dbn=False)


def track(audio_path: Path) -> Rhythm:
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw_beats, raw_down = _beat_this(dev)(str(audio_path))
        beats = regularize(np.asarray(raw_beats))
        if len(beats) < 4:
            raise RuntimeError("too few beats")
        bpb = _beats_per_bar(beats, np.asarray(raw_down))
        phase = _phase(beats, np.asarray(raw_down), bpb)
        source = "beat_this"
    except Exception as e:  # not installed, or failed: librosa beats, no downbeats
        logging.getLogger(__name__).info("Beat This! unavailable (%s); using librosa", e)
        import librosa
        y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
        _, frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
        beats = regularize(librosa.frames_to_time(frames, sr=sr))
        bpb, phase, source = 4, 0, "librosa"
    tempo = 60.0 / float(np.median(np.diff(beats))) if len(beats) > 1 else 120.0
    return Rhythm(beats, phase, bpb, tempo, source)
