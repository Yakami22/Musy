"""Note events -> guitar tablature.

Pipeline:
  1. quantize note onsets onto a 16th-note grid derived from tracked beats
  2. group simultaneous notes into events (single notes or chords)
  3. pick a string/fret for every note with a Viterbi search that keeps the
     fretting hand compact within a chord and minimizes jumps between events
  4. render as ASCII tab
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .transcribe import Note

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

TUNINGS = {
    "standard": "E2 A2 D3 G3 B3 E4",
    "drop-d": "D2 A2 D3 G3 B3 E4",
    "half-down": "D#2 G#2 C#3 F#3 A#3 D#4",
    "full-down": "D2 G2 C3 F3 A3 D4",
    "drop-c": "C2 G2 C3 F3 A3 D4",
    "dadgad": "D2 A2 D3 G3 A3 D4",
    "open-g": "D2 G2 D3 G3 B3 D4",
    "open-d": "D2 A2 D3 F#3 A3 D4",
}

_FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}


def name_to_midi(name: str) -> int:
    name = name.strip()
    pitch, octave = name[:-1], int(name[-1])
    pitch = pitch[0].upper() + pitch[1:]
    pitch = _FLATS.get(pitch, pitch)
    return NOTE_NAMES.index(pitch) + 12 * (octave + 1)


def midi_to_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def parse_tuning(spec: str) -> list[int]:
    """'standard' / 'drop-d' / 'E2 A2 D3 G3 B3 E4' (low string first) -> MIDI numbers."""
    spec = TUNINGS.get(spec.lower(), spec)
    strings = [name_to_midi(s) for s in spec.replace(",", " ").split()]
    if len(strings) < 4:
        raise ValueError(f"tuning needs at least 4 strings, got {spec!r}")
    return strings


# --------------------------------------------------------------------------- quantization

@dataclass
class Grid:
    """Maps time <-> fractional beat index using tracked beat times."""
    beats: np.ndarray
    tempo: float

    def __post_init__(self):
        b = np.asarray(self.beats, dtype=float)
        if len(b) < 2:  # no usable beats: synthesize a steady grid from the tempo
            period = 60.0 / (self.tempo or 120.0)
            start = b[0] if len(b) else 0.0
            b = start + period * np.arange(2)
        self.beats = b
        self.period = float(np.median(np.diff(b)))

    def to_beat(self, t: float) -> float:
        b = self.beats
        if t < b[0]:
            return (t - b[0]) / self.period
        if t > b[-1]:
            return len(b) - 1 + (t - b[-1]) / self.period
        return float(np.interp(t, b, np.arange(len(b))))

    def to_time(self, beat: float) -> float:
        b = self.beats
        if beat < 0:
            return b[0] + beat * self.period
        if beat > len(b) - 1:
            return b[-1] + (beat - (len(b) - 1)) * self.period
        return float(np.interp(beat, np.arange(len(b)), b))


@dataclass
class Event:
    slot: int                     # position on the subdivision grid
    pitches: list[int]
    velocities: list[float]
    fingering: dict[int, int] = field(default_factory=dict)  # string index -> fret


def group_events(notes: list[Note], grid: Grid, subdivisions: int = 4,
                 max_notes: int = 6) -> list[Event]:
    by_slot: dict[int, dict[int, float]] = {}
    for n in notes:
        slot = int(round(grid.to_beat(n.start) * subdivisions))
        bucket = by_slot.setdefault(slot, {})
        bucket[n.pitch] = max(bucket.get(n.pitch, 0.0), n.velocity)
    events = []
    for slot in sorted(by_slot):
        loudest = sorted(by_slot[slot].items(), key=lambda kv: -kv[1])[:max_notes]
        loudest.sort()
        events.append(Event(slot, [p for p, _ in loudest], [v for _, v in loudest]))
    return events


# --------------------------------------------------------------------------- fingering

def _candidates(pitches: list[int], tuning: list[int], max_fret: int, max_span: int):
    """All ways to put each pitch on a distinct string within reach."""
    options = []
    for p in pitches:
        opts = [(s, p - o) for s, o in enumerate(tuning) if 0 <= p - o <= max_fret]
        options.append(opts)
    out = []
    for combo in itertools.product(*options):
        strings = [s for s, _ in combo]
        if len(set(strings)) != len(strings):
            continue
        fretted = [f for _, f in combo if f > 0]
        if fretted and max(fretted) - min(fretted) > max_span:
            continue
        out.append(dict(combo))
    return out


def _static_cost(f: dict[int, int]) -> float:
    fretted = [fr for fr in f.values() if fr > 0]
    if not fretted:
        return 0.0
    span = max(fretted) - min(fretted)
    high = sum(max(0, fr - 12) for fr in fretted)
    # mild preference for lower positions, stronger for compact shapes
    return 0.5 * span + 0.04 * float(np.mean(fretted)) + 0.15 * high


def _hand(f: dict[int, int]) -> float | None:
    fretted = [fr for fr in f.values() if fr > 0]
    return float(min(fretted)) if fretted else None


def _transition_cost(a: dict[int, int], b: dict[int, int], gap_beats: float) -> float:
    ha, hb = _hand(a), _hand(b)
    if ha is None or hb is None:
        return 0.0
    jump = abs(ha - hb)
    cost = jump + (2.0 if jump > 4 else 0.0)
    # more time between notes makes a position shift easier
    return cost / (1.0 + 0.5 * max(gap_beats, 0.0))


def assign_fingerings(events: list[Event], tuning: list[int], max_fret: int = 22,
                      subdivisions: int = 4, max_candidates: int = 60) -> list[Event]:
    """Viterbi over per-event fingering candidates; fills `event.fingering`."""
    cands: list[list[dict[int, int]]] = []
    kept: list[Event] = []
    for ev in events:
        pitches, vels = list(ev.pitches), list(ev.velocities)
        options: list[dict[int, int]] = []
        while pitches:
            options = _candidates(pitches, tuning, max_fret, max_span=4) or \
                _candidates(pitches, tuning, max_fret, max_span=max_fret)
            if options:
                break
            # unplayable together: drop the quietest note and retry
            i = int(np.argmin(vels))
            pitches.pop(i)
            vels.pop(i)
        if not options:
            continue
        ev.pitches, ev.velocities = pitches, vels
        options.sort(key=_static_cost)
        cands.append(options[:max_candidates])
        kept.append(ev)

    if not kept:
        return []

    costs = [np.array([_static_cost(f) for f in cands[0]])]
    back: list[np.ndarray] = []
    for i in range(1, len(kept)):
        gap = (kept[i].slot - kept[i - 1].slot) / subdivisions
        prev, cur = cands[i - 1], cands[i]
        trans = np.array([[_transition_cost(p, c, gap) for p in prev] for c in cur])
        total = trans + costs[-1][None, :]
        back.append(np.argmin(total, axis=1))
        static = np.array([_static_cost(c) for c in cur])
        costs.append(total.min(axis=1) + static)

    j = int(np.argmin(costs[-1]))
    for i in range(len(kept) - 1, -1, -1):
        kept[i].fingering = cands[i][j]
        if i > 0:
            j = int(back[i - 1][j])
    return kept


# --------------------------------------------------------------------------- rendering

def string_labels(tuning: list[int]) -> list[str]:
    names = [NOTE_NAMES[m % 12] for m in tuning]
    labels = list(names)
    # convention: the highest string is lowercase when it shares the lowest string's name
    if names[-1] == names[0]:
        labels[-1] = names[-1].lower()
    width = max(len(n) for n in labels)
    return [n.ljust(width) for n in labels]


def render_tab(events: list[Event], tuning: list[int], grid: Grid, *,
               subdivisions: int = 4, beats_per_measure: int = 4,
               measures_per_line: int = 2, title: str | None = None,
               capo: int = 0) -> str:
    labels = string_labels(tuning)
    lines: list[str] = []
    if title:
        lines += [title, "=" * len(title)]
    lines.append("Tuning: " + " ".join(midi_to_name(m) for m in tuning) + " (low to high)")
    lines.append(f"Tempo: ~{grid.tempo:.0f} BPM, {beats_per_measure}/4, one column = 1/{4 * subdivisions} note")
    if capo:
        lines.append(f"Capo: fret {capo} (frets below are relative to the capo)")
    lines.append("")
    if not events:
        lines.append("(no guitar notes detected)")
        return "\n".join(lines) + "\n"

    slots_per_measure = subdivisions * beats_per_measure
    first_measure = events[0].slot // slots_per_measure
    last_measure = events[-1].slot // slots_per_measure
    at = {ev.slot: ev for ev in events}
    width = 3

    for sys_start in range(first_measure, last_measure + 1, measures_per_line):
        sys_measures = range(sys_start, min(sys_start + measures_per_line, last_measure + 1))
        t0 = grid.to_time(sys_start * beats_per_measure)
        mins, secs = divmod(max(t0, 0.0), 60)
        lines.append(f"[{int(mins)}:{secs:04.1f}]  bar {sys_start - first_measure + 1}")
        rows = [labels[s] + "|" for s in range(len(tuning))]
        for m in sys_measures:
            for slot in range(m * slots_per_measure, (m + 1) * slots_per_measure):
                ev = at.get(slot)
                for s in range(len(tuning)):
                    fret = ev.fingering.get(s) if ev else None
                    cell = "-" * width if fret is None else ("-" + str(fret)).ljust(width, "-")
                    rows[s] += cell
            rows = [r + "-|" for r in rows]
        lines += reversed(rows)  # high string on top
        lines.append("")
    return "\n".join(lines)


def tablature(notes: list[Note], tuning: list[int], tempo: float, beats: np.ndarray, *,
              max_fret: int = 22, capo: int = 0, subdivisions: int = 4,
              beats_per_measure: int = 4, measures_per_line: int = 2,
              title: str | None = None) -> tuple[str, list[Event], Grid]:
    """Full notes -> tab text pipeline."""
    grid = Grid(np.asarray(beats, dtype=float), tempo)
    # with a capo the open strings sound `capo` semitones higher and frets count from the capo
    effective = [o + capo for o in tuning]
    events = group_events(notes, grid, subdivisions, max_notes=len(tuning))
    events = assign_fingerings(events, effective, max_fret=max_fret - capo,
                               subdivisions=subdivisions)
    text = render_tab(events, tuning, grid, subdivisions=subdivisions,
                      beats_per_measure=beats_per_measure,
                      measures_per_line=measures_per_line, title=title, capo=capo)
    return text, events, grid
