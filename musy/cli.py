"""Command-line entry point: musy <mp3|youtube-url> -> stems + MIDI + guitar tab."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from . import __version__
from .fetch import download, is_url, to_wav
from .separate import DEFAULT_MODEL
from .tab import TUNINGS, midi_to_name, parse_tuning, tablature


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")[:80] or "song"


def _log(msg: str) -> None:
    print(f"[musy] {msg}", file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="musy",
        description="Separate a song with Demucs and turn its guitar stem into tablature.",
    )
    p.add_argument("source", help="path to an audio file (mp3, wav, ...) or a YouTube URL")
    p.add_argument("-o", "--out", type=Path, default=Path("output"),
                   help="output directory (a sub-folder per song is created)")
    p.add_argument("--start", type=float, help="start offset in seconds")
    p.add_argument("--duration", type=float, help="only process this many seconds")

    g = p.add_argument_group("separation")
    g.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"Demucs model (default {DEFAULT_MODEL}, the one with a guitar stem)")
    g.add_argument("--stem", default="guitar", help="stem to transcribe (default guitar)")
    g.add_argument("--shifts", type=int, default=1,
                   help="Demucs random-shift passes; more = slightly better, slower")
    g.add_argument("--no-separate", action="store_true",
                   help="skip Demucs and transcribe the input directly (e.g. a solo guitar take)")

    t = p.add_argument_group("transcription")
    t.add_argument("--onset-threshold", type=float, default=0.5,
                   help="basic-pitch onset confidence (higher = fewer notes)")
    t.add_argument("--frame-threshold", type=float, default=0.3,
                   help="basic-pitch frame confidence (higher = fewer notes)")
    t.add_argument("--min-note-ms", type=float, default=80.0, help="drop notes shorter than this")
    t.add_argument("--min-velocity", type=float, default=0.15,
                   help="drop notes quieter than this (0..1)")
    t.add_argument("--min-relative-velocity", type=float, default=0.7,
                   help="drop notes quieter than this fraction of the loudest note starting at "
                        "the same moment (removes stem bleed/overtones; 0 disables)")
    t.add_argument("--bpm", type=float, help="override detected tempo (assumes beat 1 at t=0)")

    tb = p.add_argument_group("tab")
    tb.add_argument("--tuning", default="standard",
                    help=f"preset ({', '.join(TUNINGS)}) or notes low->high, e.g. 'D2 A2 D3 G3 B3 E4'")
    tb.add_argument("--capo", type=int, default=0)
    tb.add_argument("--max-fret", type=int, default=22)
    tb.add_argument("--subdivisions", type=int, default=4,
                    help="grid steps per beat (4 = 16th notes, 2 = 8th notes)")
    tb.add_argument("--beats-per-measure", type=int, default=4)
    tb.add_argument("--measures-per-line", type=int, default=2)

    p.add_argument("--cookies-from-browser", metavar="BROWSER",
                   help="pass browser cookies to yt-dlp (helps when YouTube blocks the download)")
    p.add_argument("-q", "--quiet", action="store_true", help="don't print the tab to stdout")
    p.add_argument("--version", action="version", version=f"musy {__version__}")
    return p


def run(args: argparse.Namespace) -> Path:
    import numpy as np

    t_start = time.time()
    tuning = parse_tuning(args.tuning)

    # 1. resolve input
    if is_url(args.source):
        tmp = args.out / "_downloads"
        _log(f"downloading {args.source}")
        src, title = download(args.source, tmp, args.cookies_from_browser)
    else:
        src = Path(args.source).expanduser()
        if not src.exists():
            raise SystemExit(f"error: no such file: {src}")
        title = src.stem
    song_dir = args.out / _slug(title)
    song_dir.mkdir(parents=True, exist_ok=True)
    mix = to_wav(src, song_dir / "mix.wav", args.start, args.duration)
    _log(f"input: {title} -> {mix}")

    # 2. separate
    if args.no_separate:
        stem_path = mix
    else:
        from .separate import separate
        _log(f"separating with Demucs ({args.model}); this is the slow step on CPU")
        stems = separate(mix, song_dir / "stems", model=args.model, shifts=args.shifts)
        if args.stem not in stems:
            raise SystemExit(f"error: model {args.model} has no '{args.stem}' stem "
                             f"(available: {', '.join(stems)})")
        stem_path = stems[args.stem]
        _log("stems: " + ", ".join(str(p) for p in stems.values()))

    # 3. transcribe + beats
    from .transcribe import drop_quiet_simultaneous, track_beats, transcribe
    low = min(tuning) + args.capo
    high = max(tuning) + args.max_fret
    _log(f"transcribing {stem_path.name} (range {midi_to_name(low)}..{midi_to_name(high)})")
    notes = transcribe(stem_path, low, high, onset_threshold=args.onset_threshold,
                       frame_threshold=args.frame_threshold, min_note_ms=args.min_note_ms,
                       min_velocity=args.min_velocity)
    notes = drop_quiet_simultaneous(notes, args.min_relative_velocity)
    if args.bpm:
        tempo = args.bpm
        length = max((n.end for n in notes), default=0.0) + 4 * 60 / tempo
        beats = np.arange(0.0, length, 60.0 / tempo)
    else:
        tempo, beats = track_beats(mix)  # the full mix has the drums -> steadier beats
    _log(f"{len(notes)} notes, tempo ~{tempo:.1f} BPM")

    # 4. tab
    text, events, _ = tablature(
        notes, tuning, tempo, beats, max_fret=args.max_fret, capo=args.capo,
        subdivisions=args.subdivisions, beats_per_measure=args.beats_per_measure,
        measures_per_line=args.measures_per_line, title=title,
    )
    (song_dir / "tab.txt").write_text(text)
    _write_midi(notes, tempo, song_dir / f"{args.stem}.mid")
    (song_dir / "notes.json").write_text(json.dumps({
        "title": title, "tempo": tempo, "tuning": [midi_to_name(m) for m in tuning],
        "capo": args.capo,
        "notes": [{"start": round(n.start, 4), "end": round(n.end, 4), "pitch": n.pitch,
                   "name": midi_to_name(n.pitch), "velocity": round(n.velocity, 3)} for n in notes],
        "events": [{"slot": e.slot, "pitches": e.pitches,
                    "frets": {str(s): f for s, f in sorted(e.fingering.items())}} for e in events],
    }, indent=1))

    if not args.quiet:
        print(text)
    _log(f"done in {time.time() - t_start:.0f}s -> {song_dir}/tab.txt")
    return song_dir


def _write_midi(notes, tempo: float, path: Path) -> None:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    inst = pretty_midi.Instrument(program=pretty_midi.instrument_name_to_program("Electric Guitar (clean)"))
    for n in notes:
        inst.notes.append(pretty_midi.Note(velocity=int(30 + 97 * min(n.velocity, 1.0)),
                                           pitch=n.pitch, start=n.start, end=max(n.end, n.start + 0.05)))
    pm.instruments.append(inst)
    pm.write(str(path))


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
