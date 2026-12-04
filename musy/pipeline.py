"""End-to-end pipeline shared by the CLI and the web server."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .fetch import download, is_url, to_wav
from .tab import midi_to_name, parse_tuning

# (stage id, label, share of the total progress bar)
STAGES = [
    ("load", "Loading audio", 0.03),
    ("separate", "Separating instruments", 0.72),
    ("rhythm", "Finding beats & bars", 0.07),
    ("transcribe", "Transcribing guitar", 0.10),
    ("chords", "Recognizing chords", 0.04),
    ("tab", "Writing tab", 0.04),
]


@dataclass
class Options:
    separation: str = "best"          # best | fast | none
    tuning: str = "standard"
    capo: int = 0
    max_fret: int = 22
    start: float | None = None
    duration: float | None = None
    engine: str = "hrt"               # hrt (high-res guitar model) | basic-pitch
    onset_threshold: float | None = None   # None = the engine's tuned default
    frame_threshold: float | None = None
    min_note_ms: float = 80.0
    min_velocity: float = 0.15
    min_relative_velocity: float = 0.7
    subdivisions: int = 4
    position: str = "auto"            # neck position for the fingering: auto | open | middle | high
    techniques: bool = True           # detect bends, vibrato, slides, hammer-ons, muted strums
    measures_per_line: int = 2
    bpm: float | None = None
    stem: str = "guitar"
    cookies_from_browser: str | None = None


class Reporter:
    """Turns per-stage progress into one overall 0..1 value plus a stage label."""

    def __init__(self, callback: Callable[[str, str, float], None] | None):
        self.cb = callback
        self.offsets, acc = {}, 0.0
        for sid, label, share in STAGES:
            self.offsets[sid] = (acc, share, label)
            acc += share

    def __call__(self, stage: str, frac: float = 0.0) -> None:
        if self.cb:
            lo, share, label = self.offsets[stage]
            self.cb(stage, label, min(1.0, lo + share * max(0.0, min(frac, 1.0))))


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")[:80] or "song"


def run(source: str, out_root: Path, opts: Options,
        progress: Callable[[str, str, float], None] | None = None,
        song_dir: Path | None = None, title: str | None = None) -> dict:
    """Process `source` (file path or URL). Writes outputs and returns the result dict."""
    t0 = time.time()
    rep = Reporter(progress)
    tuning = parse_tuning(opts.tuning)

    # 1. input
    rep("load")
    if is_url(source):
        src, fetched = download(source, out_root / "_downloads", opts.cookies_from_browser)
        title = title or fetched
    else:
        src = Path(source).expanduser()
        if not src.exists():
            raise FileNotFoundError(f"no such file: {src}")
        title = title or src.stem
    song_dir = song_dir or out_root / slug(title)
    song_dir.mkdir(parents=True, exist_ok=True)
    mix = to_wav(src, song_dir / "mix.wav", opts.start, opts.duration)
    rep("load", 1)

    # 2. separation
    stems: dict[str, Path] = {}
    if opts.separation == "none":
        stem_path = mix
    else:
        from .separate import separate
        stems = separate(mix, song_dir / "stems", mode=opts.separation,
                         progress=lambda f: rep("separate", f))
        if opts.stem not in stems:
            raise ValueError(f"no '{opts.stem}' stem (available: {', '.join(stems)})")
        stem_path = stems[opts.stem]
    rep("separate", 1)

    # 3. rhythm (on the full mix: the drums carry the beat)
    from .rhythm import Rhythm, track
    if opts.bpm:
        length = float(_duration(mix))
        beats = np.arange(0.0, length + 60 / opts.bpm, 60.0 / opts.bpm)
        rhythm = Rhythm(beats, 0, 4, opts.bpm, "fixed")
    else:
        rhythm = track(mix)
    rep("rhythm", 1)

    # 4. transcription
    from .transcribe import drop_quiet_simultaneous, estimate_tuning, retuned_copy, transcribe
    low, high = min(tuning) + opts.capo, max(tuning) + opts.max_fret
    cents = estimate_tuning(stem_path)
    source, factor = stem_path, 1.0
    if abs(cents) > 15:  # off A440 (old recordings, bands tuned to each other): correct first
        source = song_dir / "retuned.wav"
        factor = retuned_copy(stem_path, cents, source)
    notes = transcribe(source, low, high, engine=opts.engine, onset_threshold=opts.onset_threshold,
                       frame_threshold=opts.frame_threshold, min_note_ms=opts.min_note_ms,
                       min_velocity=opts.min_velocity)
    if factor != 1.0:
        for n in notes:
            n.start, n.end = n.start / factor, n.end / factor
    if opts.engine == "basic-pitch":  # the high-res model needs no bleed filter
        notes = drop_quiet_simultaneous(notes, opts.min_relative_velocity)
    rep("transcribe", 0.7)
    if opts.techniques:
        from .techniques import detect
        notes = detect(stem_path, notes)
    rep("transcribe", 1)

    # 5. chords: harmonic stems (no drums/vocals), bass for the root
    from .chords import recognize
    harmonic = [stems[k] for k in ("guitar", "piano", "other", "bass") if k in stems] or [mix]
    chords = recognize(harmonic, stems.get("bass"), rhythm.beats, rhythm.downbeat_phase,
                       rhythm.beats_per_bar)
    # name chord roots the way the key spells them (Db, not C#, in Ab major)
    from .theory import detect_key, respell
    key = detect_key([{"start": c.start, "end": c.end, "label": c.label} for c in chords],
                     [{"start": n.start, "end": n.end, "pitch": n.pitch, "dead": n.dead} for n in notes])
    if key:
        for c in chords:
            c.label = respell(c.label, key["tonic"], key["mode"])
    rep("chords", 1)

    # 6. tab + exports
    from .export import alphatex
    from .tab import POSITION_LOCK, set_position, tablature
    with POSITION_LOCK:
        set_position(opts.position)
        try:
            text, events, grid = tablature(
                notes, tuning, rhythm.tempo, rhythm.beats, max_fret=opts.max_fret, capo=opts.capo,
                subdivisions=opts.subdivisions, beats_per_measure=rhythm.beats_per_bar,
                measures_per_line=opts.measures_per_line, title=title,
                downbeat_phase=rhythm.downbeat_phase, chords=chords)
        finally:
            set_position("auto")
    tex, first_bar = alphatex(events, tuning, grid, title=title, chords=chords,
                              subdivisions=opts.subdivisions,
                              beats_per_bar=rhythm.beats_per_bar, capo=opts.capo)
    (song_dir / "tab.txt").write_text(text)
    (song_dir / "tab.alphatex").write_text(tex)
    _write_midi(notes, rhythm.tempo, song_dir / f"{opts.stem}.mid")

    result = {
        "title": title,
        "duration": _duration(mix),
        "tempo": round(rhythm.tempo, 2),
        "beats_per_bar": rhythm.beats_per_bar,
        "beat_source": rhythm.source,
        "beats": [round(float(b), 4) for b in rhythm.beats],
        "downbeat_phase": rhythm.downbeat_phase,
        "downbeats": [round(float(b), 4) for b in rhythm.downbeats],
        "first_bar": first_bar,
        "tuning": [midi_to_name(m) for m in tuning],
        "capo": opts.capo,
        "separation": opts.separation,
        "engine": opts.engine,
        "tuning_cents": round(cents, 1),
        "chords": [{"start": round(c.start, 3), "end": round(c.end, 3), "label": c.label} for c in chords],
        "notes": [_note_json(n) for n in notes],
        "technique_counts": _technique_counts(notes),
        "events": [{"slot": e.slot, "end_slot": e.end_slot, "pitches": e.pitches,
                    "frets": {str(s): f for s, f in sorted(e.fingering.items())}} for e in events],
        "event_times": [round(grid.to_time(e.slot / opts.subdivisions), 4) for e in events],
        "subdivisions": opts.subdivisions,
        "position": opts.position,
        "alphatex": tex,
        "files": sorted(p.name for p in song_dir.glob("*") if p.is_file()),
        "stems": sorted(stems),
        "options": asdict(opts),
        "elapsed": round(time.time() - t0, 1),
    }
    # the tab played by a plucked-string synth, on the recording's timeline (a mixer track)
    try:
        from .synth import write as write_synth
        (song_dir / "stems").mkdir(exist_ok=True)
        write_synth(result["notes"], result["duration"], song_dir / "stems" / "tabsynth.wav")
    except Exception as e:  # optional: never fail a song over it
        import logging
        logging.getLogger(__name__).warning("tab synth failed: %s", e)

    # song sections and the "how this song works" explanation
    from .theory import explain, sections
    try:
        result["sections"] = sections(mix, result["beats"], result["downbeat_phase"],
                                      result["beats_per_bar"], result["duration"])
    except Exception:  # never fail a whole song over the structure analysis
        result["sections"] = []
    result["learn"] = explain(result)
    result["key"] = result["learn"].get("key", {})
    (song_dir / "notes.json").write_text(json.dumps(result, indent=1))
    rep("tab", 1)
    return result


def retab(song_dir: Path, position: str | None = None, capo: int | None = None) -> dict:
    """Re-finger an analysed song from its saved notes (no audio work): new neck
    position and/or capo. Rewrites tab.txt / tab.alphatex / notes.json; returns the result."""
    from .chords import Chord
    from .export import alphatex
    from .tab import POSITION_LOCK, POSITIONS, set_position, tablature
    from .transcribe import Note

    r = json.loads((song_dir / "notes.json").read_text())
    position = position or r.get("position", "auto")
    if position not in POSITIONS:
        raise ValueError(f"position must be one of {', '.join(POSITIONS)}")
    capo = r.get("capo", 0) if capo is None else capo
    opts = r["options"]
    tuning = parse_tuning(opts["tuning"])
    fields = set(Note.__dataclass_fields__)
    notes = [Note(**{k: v for k, v in n.items() if k in fields}) for n in r["notes"]]
    chords = [Chord(c["start"], c["end"], c["label"]) for c in r["chords"]]
    with POSITION_LOCK:
        set_position(position)
        try:
            text, events, grid = tablature(
                notes, tuning, r["tempo"], np.array(r["beats"]), max_fret=opts["max_fret"], capo=capo,
                subdivisions=r["subdivisions"], beats_per_measure=r["beats_per_bar"],
                measures_per_line=opts["measures_per_line"], title=r["title"],
                downbeat_phase=r["downbeat_phase"], chords=chords)
        finally:
            set_position("auto")
    tex, first_bar = alphatex(events, tuning, grid, title=r["title"], chords=chords,
                              subdivisions=r["subdivisions"], beats_per_bar=r["beats_per_bar"], capo=capo)
    (song_dir / "tab.txt").write_text(text)
    (song_dir / "tab.alphatex").write_text(tex)
    r.update(position=position, capo=capo, alphatex=tex, first_bar=first_bar,
             events=[{"slot": e.slot, "end_slot": e.end_slot, "pitches": e.pitches,
                      "frets": {str(s): f for s, f in sorted(e.fingering.items())}} for e in events],
             event_times=[round(grid.to_time(e.slot / r["subdivisions"]), 4) for e in events])
    from .theory import explain
    r["learn"] = explain(r)  # neck position etc. depend on the fingering
    (song_dir / "notes.json").write_text(json.dumps(r, indent=1))
    return r


def _note_json(n) -> dict:
    d = {"start": round(n.start, 4), "end": round(n.end, 4), "pitch": n.pitch,
         "name": "x" if n.dead else midi_to_name(n.pitch), "velocity": round(n.velocity, 3)}
    for k, cast in (("bend", float), ("release", bool), ("vibrato", bool), ("slide_in", int),
                    ("legato", str), ("dead", bool)):
        v = getattr(n, k)
        if v:
            d[k] = cast(v)
    return d


def _technique_counts(notes) -> dict:
    return {"bends": sum(1 for n in notes if n.bend), "vibrato": sum(1 for n in notes if n.vibrato),
            "slides": sum(1 for n in notes if n.slide_in or n.legato == "slide"),
            "hammer_pull": sum(1 for n in notes if n.legato in ("hammer", "pull")),
            "muted": sum(1 for n in notes if n.dead)}


def _duration(path: Path) -> float:
    import soundfile as sf
    return round(sf.info(str(path)).duration, 3)


def _write_midi(notes, tempo: float, path: Path) -> None:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    inst = pretty_midi.Instrument(program=pretty_midi.instrument_name_to_program("Electric Guitar (clean)"))
    for n in notes:
        if n.dead or n.pitch < 0:  # muted strums have no pitch
            continue
        inst.notes.append(pretty_midi.Note(velocity=int(30 + 97 * min(n.velocity, 1.0)), pitch=n.pitch,
                                           start=n.start, end=max(n.end, n.start + 0.05)))
    pm.instruments.append(inst)
    pm.write(str(path))
