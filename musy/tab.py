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
    phase: int = 0  # index of a beat that is a downbeat; beat 0 of the grid is placed there

    def __post_init__(self):
        b = np.asarray(self.beats, dtype=float)
        if len(b) < 2:  # no usable beats: synthesize a steady grid from the tempo
            period = 60.0 / (self.tempo or 120.0)
            start = b[0] if len(b) else 0.0
            b = start + period * np.arange(2)
        self.beats = b
        self.period = float(np.median(np.diff(b)))

    def to_beat(self, t: float) -> float:
        """Fractional beat index of time t, counted from the downbeat at `phase`."""
        b = self.beats
        if t < b[0]:
            raw = (t - b[0]) / self.period
        elif t > b[-1]:
            raw = len(b) - 1 + (t - b[-1]) / self.period
        else:
            raw = float(np.interp(t, b, np.arange(len(b))))
        return raw - self.phase

    def to_time(self, beat: float) -> float:
        beat = beat + self.phase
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
    fingering: dict[int, int] = field(default_factory=dict)  # string index -> fret (-1 = muted x)
    end_slot: int = 0             # where the longest note of the event ends (grid slots)
    notes: dict[int, Note] = field(default_factory=dict)     # pitch -> note (techniques)
    dead: bool = False            # a muted strum (only x's)

    def note_on(self, string: int, tuning: list[int]) -> Note | None:
        fret = self.fingering.get(string)
        if fret is None or fret < 0:
            return None
        return self.notes.get(tuning[string] + fret)


def group_events(notes: list[Note], grid: Grid, subdivisions: int = 4,
                 max_notes: int = 6) -> list[Event]:
    by_slot: dict[int, dict[int, Note]] = {}
    dead_slots: set[int] = set()
    ends: dict[int, int] = {}
    for n in notes:
        slot = int(round(grid.to_beat(n.start) * subdivisions))
        end = max(slot + 1, int(round(grid.to_beat(n.end) * subdivisions)))
        if n.dead:
            dead_slots.add(slot)
            ends[slot] = max(ends.get(slot, 0), slot + 1)
            continue
        bucket = by_slot.setdefault(slot, {})
        if n.pitch not in bucket or n.velocity > bucket[n.pitch].velocity:
            bucket[n.pitch] = n
        ends[slot] = max(ends.get(slot, 0), end)
    events = []
    for slot in sorted(set(by_slot) | dead_slots):
        if slot not in by_slot:  # a muted strum with no pitched note at the same moment
            events.append(Event(slot, [], [], end_slot=ends[slot], dead=True))
            continue
        loudest = sorted(by_slot[slot].values(), key=lambda n: -n.velocity)[:max_notes]
        loudest.sort(key=lambda n: n.pitch)
        events.append(Event(slot, [n.pitch for n in loudest], [n.velocity for n in loudest],
                            end_slot=ends[slot], notes={n.pitch: n for n in loudest}))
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


# Fingering cost weights (tuned on GuitarSet string annotations, see scripts/benchmark.py)
COST = {
    "span": 1.0,        # per fret of stretch inside a shape
    "position": 0.04,   # per fret of average hand position (prefer lower positions)
    "high": 0.15,       # extra per fret above the 12th
    "open": 0.0,        # bonus (negative cost) per open string
    "skip": 0.5,        # per unused string inside a chord shape (non-adjacent strings)
    "jump": 1.0,        # per fret the hand moves between events
    "big_jump": 2.0,    # extra when the hand moves more than 4 frets
    "gap": 0.5,         # how much a longer gap discounts movement cost
    "string_move": 0.0, # per string the (single-note) line moves across
    "open_far": 0.25,    # per fret above the 4th when switching between open strings and a fretted shape
    "target_weight": 0.6,  # per fret between a shape and the requested neck position
    "prior": 2.0,       # weight of the learned P(string | pitch) prior (-log prob)
}

# Neck position presets (fret around which the hand should sit); None = let the model choose
POSITIONS = {"auto": None, "open": 2, "middle": 7, "high": 12}
TARGET: list[float | None] = [None]
POSITION_LOCK = __import__("threading").Lock()  # hold while a position is set and used


def set_position(name_or_fret: str | float | None) -> None:
    if isinstance(name_or_fret, str):
        TARGET[0] = POSITIONS[name_or_fret]
    else:
        TARGET[0] = name_or_fret


# Learned from GuitarSet: how often a pitch is played on each string. Keyed by
# (standard-tuning pitch, string) so it also applies to other tunings and capo
# positions by fret. Holds -log P(string | pitch).
STANDARD = [40, 45, 50, 55, 59, 64]
STRING_PRIOR: dict[tuple[int, int], float] = {}


def load_prior(counts: dict[tuple[int, int], int], smoothing: float = 1.0) -> None:
    """counts[(pitch, string)] in standard tuning -> STRING_PRIOR."""
    STRING_PRIOR.clear()
    by_pitch: dict[int, float] = {}
    for (p, _), c in counts.items():
        by_pitch[p] = by_pitch.get(p, 0.0) + c
    for (p, s), c in counts.items():
        STRING_PRIOR[(p, s)] = -float(np.log((c + smoothing) / (by_pitch[p] + 6 * smoothing)))


def _load_default_prior() -> None:
    import json
    from pathlib import Path
    path = Path(__file__).parent / "data" / "string_prior.json"
    if path.exists():
        rows = json.loads(path.read_text())["counts"]
        load_prior({(STANDARD[s] + f, s): c for s, f, c in rows})


_load_default_prior()


def _static_cost(f: dict[int, int], tuning: list[int] | None = None) -> float:
    fretted = [fr for fr in f.values() if fr > 0]
    opens = len(f) - len(fretted)
    cost = -COST["open"] * opens
    if TARGET[0] is not None:  # requested neck position (open strings count as fret 0)
        cost += COST["target_weight"] * abs(float(np.mean(list(f.values()))) - TARGET[0])
    if COST["prior"] and STRING_PRIOR and tuning is not None and len(tuning) == 6:
        # look up by (string, fret) as if in standard tuning: habits are about hand shapes
        cost += COST["prior"] * sum(STRING_PRIOR.get((STANDARD[s] + fr, s), 6.0)
                                    for s, fr in f.items()) / len(f)
    if len(f) > 1:
        strings = sorted(f)
        cost += COST["skip"] * (strings[-1] - strings[0] + 1 - len(strings))
    if not fretted:
        return cost
    span = max(fretted) - min(fretted)
    high = sum(max(0, fr - 12) for fr in fretted)
    return cost + COST["span"] * span + COST["position"] * float(np.mean(fretted)) + COST["high"] * high


def _hand(f: dict[int, int]) -> float | None:
    fretted = [fr for fr in f.values() if fr > 0]
    return float(min(fretted)) if fretted else None


def _transition_cost(a: dict[int, int], b: dict[int, int], gap_beats: float) -> float:
    cost = 0.0
    if COST["string_move"] and len(a) == 1 and len(b) == 1:
        cost += COST["string_move"] * abs(next(iter(a)) - next(iter(b)))
    ha, hb = _hand(a), _hand(b)
    if ha is not None and hb is not None:
        jump = abs(ha - hb)
        cost += COST["jump"] * jump + (COST["big_jump"] if jump > 4 else 0.0)
    elif (ha is None) != (hb is None):
        # an open-string-only shape next to a fretted one: easy near the nut, awkward up the neck
        cost += COST["open_far"] * max(0.0, (ha if ha is not None else hb) - 4)
    # more time between notes makes a position shift easier
    return cost / (1.0 + COST["gap"] * max(gap_beats, 0.0))


def assign_fingerings(events: list[Event], tuning: list[int], max_fret: int = 22,
                      subdivisions: int = 4, max_candidates: int = 60) -> list[Event]:
    """Viterbi over per-event fingering candidates; fills `event.fingering`."""
    cands: list[list[dict[int, int]]] = []
    kept: list[Event] = []
    dead_events = [ev for ev in events if ev.dead]
    for ev in events:
        if ev.dead:
            continue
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
        ev.notes = {p: ev.notes[p] for p in pitches if p in ev.notes}
        bent = {p for p, n in ev.notes.items() if n.bend}
        if bent:  # a bend needs a fretted string: drop open-string options when possible
            fretted = [f for f in options if all(f[s] > 0 for s in f if tuning[s] + f[s] in bent)]
            options = fretted or options
        options.sort(key=lambda f: _static_cost(f, tuning))
        cands.append(options[:max_candidates])
        kept.append(ev)

    if not kept:
        return _finger_dead(dead_events, [])

    def legato_into(ev: Event) -> bool:
        return len(ev.notes) == 1 and next(iter(ev.notes.values())).legato != ""

    costs = [np.array([_static_cost(f, tuning) for f in cands[0]])]
    back: list[np.ndarray] = []
    for i in range(1, len(kept)):
        gap = (kept[i].slot - kept[i - 1].slot) / subdivisions
        prev, cur = cands[i - 1], cands[i]
        trans = np.array([[_transition_cost(p, c, gap) for p in prev] for c in cur])
        if legato_into(kept[i]) and len(kept[i - 1].pitches) == 1:
            # hammer-ons, pull-offs and slides happen on one string
            same = np.array([[1.0 if set(c) == set(p) else 0.0 for p in prev] for c in cur])
            trans = trans + 2.5 * (1 - same)
        total = trans + costs[-1][None, :]
        back.append(np.argmin(total, axis=1))
        static = np.array([_static_cost(c, tuning) for c in cur])
        costs.append(total.min(axis=1) + static)

    j = int(np.argmin(costs[-1]))
    for i in range(len(kept) - 1, -1, -1):
        kept[i].fingering = cands[i][j]
        if i > 0:
            j = int(back[i - 1][j])
    # keep legato marks only where they are playable: one note, same string, a different fret
    for ev in kept:
        if len(ev.notes) > 1:
            for n in ev.notes.values():
                n.legato = ""
    for prev, ev in zip(kept, kept[1:]):
        if not legato_into(ev):
            continue
        n = next(iter(ev.notes.values()))
        (s_cur, f_cur), = ev.fingering.items()
        f_prev = prev.fingering.get(s_cur)
        if len(prev.fingering) != 1 or f_prev is None or f_prev == f_cur or f_prev < 0:
            n.legato = ""
        elif n.legato != "slide":
            n.legato = "hammer" if f_cur > f_prev else "pull"
    return _finger_dead(dead_events, kept)


def _finger_dead(dead: list[Event], fingered: list[Event]) -> list[Event]:
    """Muted strums go on the strings of the shape being played (or D-G-B by default)."""
    out = sorted(fingered + dead, key=lambda e: e.slot)
    shape: list[int] = [2, 3, 4]
    for ev in out:
        if ev.dead:
            ev.fingering = {s: -1 for s in shape}
        elif len(ev.fingering) >= 2:
            shape = sorted(ev.fingering)
    return out


# --------------------------------------------------------------------------- rendering

def _ascii_token(fret: int, note: Note | None) -> str:
    """Fret number with standard tab symbols: x muted, h/p hammer/pull, / \\ slides,
    b bend, r release, ~ vibrato."""
    if fret < 0:
        return "x"
    tok = str(fret)
    if note is None:
        return tok
    if note.legato == "hammer":
        tok = "h" + tok
    elif note.legato == "pull":
        tok = "p" + tok
    elif note.legato == "slide":
        tok = ("/" if note.slide_dir >= 0 else "\\") + tok
    elif note.slide_in:
        tok = ("/" if note.slide_in < 0 else "\\") + tok  # from below = sliding up
    if note.bend:
        tok += "b"
    elif note.vibrato:
        tok += "~"
    return tok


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
               capo: int = 0, chords: list | None = None) -> str:
    labels = string_labels(tuning)
    lines: list[str] = []
    if title:
        lines += [title, "=" * len(title)]
    lines.append("Tuning: " + " ".join(midi_to_name(m) for m in tuning) + " (low to high)")
    lines.append(f"Tempo: ~{grid.tempo:.0f} BPM, {beats_per_measure}/4, one column = 1/{4 * subdivisions} note")
    lines.append("Symbols: x muted  h hammer-on  p pull-off  / slide  b bend  ~ vibrato")
    chord_slots: dict[int, str] = {}
    for c in chords or []:
        if c.label != "N":
            chord_slots.setdefault(int(round(grid.to_beat(c.start) * subdivisions)), c.label)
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
        chord_row: list[str] = []
        for m in sys_measures:
            for slot in range(m * slots_per_measure, (m + 1) * slots_per_measure):
                name = chord_slots.get(slot)
                col = len(rows[0])
                if name and len("".join(chord_row)) <= col:
                    chord_row.append(" " * (col - len("".join(chord_row))) + name + " ")
                ev = at.get(slot)
                for s in range(len(tuning)):
                    fret = ev.fingering.get(s) if ev else None
                    if fret is None:
                        rows[s] += "-" * width
                        continue
                    tok = _ascii_token(fret, ev.note_on(s, tuning))
                    rows[s] += ("-" + tok).ljust(width, "-") if len(tok) < width else tok[:width]
            rows = [r + "-|" for r in rows]
        if chord_slots:
            lines.append("".join(chord_row).rstrip())
        lines += reversed(rows)  # high string on top
        lines.append("")
    return "\n".join(lines)


def tablature(notes: list[Note], tuning: list[int], tempo: float, beats: np.ndarray, *,
              max_fret: int = 22, capo: int = 0, subdivisions: int = 4,
              beats_per_measure: int = 4, measures_per_line: int = 2,
              title: str | None = None, downbeat_phase: int = 0,
              chords: list | None = None) -> tuple[str, list[Event], Grid]:
    """Full notes -> tab text pipeline."""
    grid = Grid(np.asarray(beats, dtype=float), tempo, downbeat_phase)
    # with a capo the open strings sound `capo` semitones higher and frets count from the capo
    effective = [o + capo for o in tuning]
    events = group_events(notes, grid, subdivisions, max_notes=len(tuning))
    events = assign_fingerings(events, effective, max_fret=max_fret - capo,
                               subdivisions=subdivisions)
    text = render_tab(events, tuning, grid, subdivisions=subdivisions,
                      beats_per_measure=beats_per_measure,
                      measures_per_line=measures_per_line, title=title, capo=capo,
                      chords=chords)
    return text, events, grid
