"""Export tab events as alphaTex (rendered by alphaTab as notation + tab with playback)."""

from __future__ import annotations

from .chords import Chord
from .tab import Event, Grid, midi_to_name

# durations expressible without ties, in 16th-note units -> (alphaTex duration, dotted)
_DUR = [(16, 1, False), (12, 2, True), (8, 2, False), (6, 4, True), (4, 4, False),
        (3, 8, True), (2, 8, False), (1, 16, False)]


def _split(units: int) -> list[tuple[int, bool]]:
    """Greedy split of a length (16ths) into standard (dotted) note values."""
    out = []
    while units > 0:
        for u, d, dot in _DUR:
            if u <= units:
                out.append((d, dot))
                units -= u
                break
    return out


def _beat(content: str, dur: int, dot: bool, chord: str | None = None) -> str:
    effects = []
    if dot:
        effects.append("d")
    if chord:
        effects.append(f'ch "{chord}"')
    return f"{content}.{dur}" + (" {" + " ".join(effects) + "}" if effects else "")


def _esc(s: str) -> str:
    return s.replace("\\", "").replace('"', "'")


def alphatex(events: list[Event], tuning: list[int], grid: Grid, *, title: str = "",
             chords: list[Chord] | None = None, subdivisions: int = 4,
             beats_per_bar: int = 4, capo: int = 0) -> tuple[str, int]:
    """Return (alphaTex source, index of the first rendered bar on the beat grid)."""
    unit = 4 // subdivisions if subdivisions in (1, 2, 4) else 1  # 16ths per grid slot
    slots_per_bar = subdivisions * beats_per_bar
    n_strings = len(tuning)
    tuning_str = " ".join(midi_to_name(m) for m in reversed(tuning))

    chord_at_slot: dict[int, str] = {}
    for c in chords or []:
        if c.label != "N":
            chord_at_slot.setdefault(int(round(grid.to_beat(c.start) * subdivisions)), c.label)

    head = [f'\\title "{_esc(title) or "Untitled"}"', '\\subtitle "Transcribed with Musy"',
            f"\\tempo {max(30, round(grid.tempo))}", ".", '\\track "Guitar"', "\\instrument 27",
            "\\staff {score tabs}", f"\\tuning ({tuning_str})"]
    if capo:
        head.append(f"\\capo {capo}")
    if not events:
        return "\n".join(head + [f"\\ts {beats_per_bar} 4 r.1 |"]), 0

    # techniques that alphaTab marks on the *origin* note (hammer-on/pull-off arcs, legato
    # slides): find, for each legato note, the previous note on the same string
    origin_fx: dict[tuple[int, int], str] = {}
    last_on_string: dict[int, Event] = {}
    for ev in events:
        for s_, fr in ev.fingering.items():
            n = ev.note_on(s_, tuning)
            if n is not None and n.legato and s_ in last_on_string and len(ev.fingering) == 1:
                origin_fx[(last_on_string[s_].slot, s_)] = "sl" if n.legato == "slide" else "h"
            last_on_string[s_] = ev

    def note_tex(ev: Event, s_: int, fr: int) -> str:
        if fr < 0:
            return f"x.{n_strings - s_}"
        fx = []
        n = ev.note_on(s_, tuning)
        if n is not None:
            if n.bend:
                q = max(1, int(round(n.bend * 2)))  # alphaTab bend values are quarter tones
                fx.append(f"b (0 {q} {q} 0)" if n.release else f"b (0 {q})")
            if n.vibrato:
                fx.append("v")
            if n.slide_in:
                fx.append("sib" if n.slide_in < 0 else "sia")
        if (ev.slot, s_) in origin_fx:
            fx.append(origin_fx[(ev.slot, s_)])
        return f"{fr}.{n_strings - s_}" + ("{" + " ".join(fx) + "}" if fx else "")

    first_bar = min(events[0].slot // slots_per_bar, 0)
    last_bar = events[-1].slot // slots_per_bar
    by_bar: dict[int, list[Event]] = {}
    for ev in events:
        by_bar.setdefault(ev.slot // slots_per_bar, []).append(ev)

    bars = []
    for b in range(first_bar, last_bar + 1):
        start = b * slots_per_bar
        evs = by_bar.get(b, [])
        items: list[str] = []
        pos = start  # current slot inside the bar
        pending_chords = {s: n for s, n in chord_at_slot.items() if start <= s < start + slots_per_bar}

        def take_chord(lo: int, hi: int) -> str | None:
            for s in sorted(pending_chords):
                if lo <= s < hi:
                    return pending_chords.pop(s)
            return None

        def rest(upto: int) -> None:
            nonlocal pos
            while pos < upto:
                # rests stop at beat boundaries so the notation stays readable
                beat_end = ((pos - start) // subdivisions + 1) * subdivisions + start
                seg = min(upto, beat_end) - pos
                for d, dot in _split(seg * unit):
                    items.append(_beat("r", d, dot, take_chord(pos, pos + seg)))
                pos += seg

        for i, ev in enumerate(evs):
            rest(ev.slot)
            nxt = evs[i + 1].slot if i + 1 < len(evs) else start + slots_per_bar
            length = max(1, min(ev.end_slot, nxt) - ev.slot)
            frets = sorted(ev.fingering.items())
            notes = " ".join(note_tex(ev, s, fr) for s, fr in frets)
            content = notes if len(frets) == 1 else f"({notes})"
            parts = _split(length * unit)
            d, dot = parts[0]
            items.append(_beat(content, d, dot, take_chord(ev.slot, ev.slot + length)))
            pos = ev.slot + sum((16 // dd) * (1.5 if dt else 1) for dd, dt in parts[:1]) / unit
            pos = int(round(pos))
            rest(nxt)
        rest(start + slots_per_bar)
        bars.append(" ".join(items))

    body = f"\\ts {beats_per_bar} 4 " + " |\n".join(bars) + " |"
    return "\n".join(head + [body]), first_bar
