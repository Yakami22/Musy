"""Beat-synchronous chord recognition (chroma templates + Viterbi smoothing).

The harmonic stems (everything but drums and vocals) give the chroma; the bass
stem, when available, adds weight to the chord root. Chord changes are cheaper
on bar lines than mid-bar.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
QUALITIES = {"": [0, 4, 7], "m": [0, 3, 7], "7": [0, 4, 7, 10], "m7": [0, 3, 7, 10]}


@dataclass
class Chord:
    start: float
    end: float
    label: str  # e.g. "Am", "G7", "N" (no chord)


def _templates() -> tuple[list[str], np.ndarray, np.ndarray]:
    labels, temps, roots = [], [], []
    for root in range(12):
        for q, ivs in QUALITIES.items():
            t = np.zeros(12)
            for k, iv in enumerate(ivs):
                t[(root + iv) % 12] = 1.0 if k < 3 else 0.7
            labels.append(NAMES[root] + q)
            temps.append(t / np.linalg.norm(t))
            roots.append(root)
    return labels, np.array(temps), np.array(roots)


def _load(paths: list[Path], sr: int) -> np.ndarray | None:
    import librosa
    ys = [librosa.load(str(p), sr=sr, mono=True)[0] for p in paths if p and Path(p).exists()]
    if not ys:
        return None
    n = min(len(y) for y in ys)
    return sum(y[:n] for y in ys)


def recognize(harmonic: list[Path], bass: Path | None, beats: np.ndarray, downbeat_phase: int = 0,
              beats_per_bar: int = 4, switch_cost: float = 0.35, min_beats: float = 2.0) -> list[Chord]:
    import librosa

    sr, hop = 22050, 512
    y = _load(harmonic, sr)
    if y is None or len(beats) < 2:
        return []
    frames = librosa.time_to_frames(beats, sr=sr, hop_length=hop)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C2"), n_octaves=5)
    sync = librosa.util.sync(chroma, frames, aggregate=np.median)  # (12, n_beats + 1)
    energy = np.linalg.norm(sync, axis=0)
    norm = sync / (energy + 1e-9)

    labels, temps, roots = _templates()
    score = temps @ norm  # (n_chords, n_segments)
    yb = _load([bass], sr) if bass else None
    if yb is not None:
        bc = librosa.feature.chroma_cqt(y=yb, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C1"), n_octaves=3)
        bsync = librosa.util.sync(bc, frames, aggregate=np.median)
        bsync = bsync / (bsync.max(axis=0, keepdims=True) + 1e-9)
        score = score + 0.25 * bsync[roots]
    # "no chord" when the harmonic stems are near silent
    quiet = energy < 0.1 * np.median(energy[energy > 0]) if np.any(energy > 0) else np.ones_like(energy, bool)
    n_seg = score.shape[1]

    # Viterbi: cheaper to change chord on a bar line, a bit cheaper on the half bar
    cost = -score
    dp = cost[:, 0].copy()
    back = np.zeros((len(labels), n_seg), dtype=int)
    for t in range(1, n_seg):
        beat_idx = t - 1  # segment t starts at beats[t-1]
        pos = (beat_idx - downbeat_phase) % beats_per_bar
        sc = switch_cost * (0.3 if pos == 0 else 0.7 if pos == beats_per_bar // 2 else 1.0)
        best_prev = int(np.argmin(dp))
        stay = dp
        switch = dp[best_prev] + sc
        choose_switch = switch < stay
        back[:, t] = np.where(choose_switch, best_prev, np.arange(len(labels)))
        dp = np.minimum(stay, switch) + cost[:, t]
    path = [int(np.argmin(dp))]
    for t in range(n_seg - 1, 0, -1):
        path.append(back[path[-1], t])
    path.reverse()

    # segment boundaries: [0, beats..., end]
    bounds = np.concatenate([[0.0], beats, [beats[-1] + float(np.median(np.diff(beats)))]])
    chords: list[Chord] = []
    for t, k in enumerate(path):
        # t == 0 is the stretch before the first tracked beat: usually silence or a pickup
        lab = "N" if quiet[t] or t == 0 else labels[k]
        s, e = float(bounds[t]), float(bounds[t + 1])
        if chords and chords[-1].label == lab:
            chords[-1].end = e
        else:
            chords.append(Chord(s, e, lab))
    period = float(np.median(np.diff(beats)))
    return _merge_short([c for c in chords if c.end - c.start > 0.05], min_beats * period * 0.95)


def _merge_short(chords: list[Chord], min_len: float) -> list[Chord]:
    """Fold chords shorter than min_len into the longer neighbour (passing tones, horn lines)."""
    chords = [Chord(c.start, c.end, c.label) for c in chords]
    while True:
        short = [i for i, c in enumerate(chords) if c.label != "N" and c.end - c.start < min_len]
        if not short or len(chords) < 2:
            break
        i = min(short, key=lambda k: chords[k].end - chords[k].start)
        prev = chords[i - 1] if i > 0 else None
        nxt = chords[i + 1] if i + 1 < len(chords) else None
        cand = [c for c in (prev, nxt) if c is not None and c.label != "N"]
        if not cand:
            chords[i].label = "N"
            continue
        target = max(cand, key=lambda c: c.end - c.start)
        if target is prev:
            prev.end = chords[i].end
        else:
            nxt.start = chords[i].start
        chords.pop(i)
        merged: list[Chord] = []
        for c in chords:  # re-join neighbours that now share a label
            if merged and merged[-1].label == c.label:
                merged[-1].end = c.end
            else:
                merged.append(c)
        chords = merged
    return chords


def chord_at(chords: list[Chord], t: float) -> str | None:
    for c in chords:
        if c.start <= t < c.end:
            return c.label
    return None
