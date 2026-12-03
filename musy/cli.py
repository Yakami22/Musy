"""Command-line entry point: musy <mp3|youtube-url> -> stems + MIDI + guitar tab."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .pipeline import Options, run as run_pipeline, slug
from .tab import TUNINGS


def _log(msg: str) -> None:
    print(f"[musy] {msg}", file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    d = Options()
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
    g.add_argument("--separation", choices=["best", "fast", "none"], default=d.separation,
                   help="best: htdemucs_ft then htdemucs_6s (cleaner, ~6x slower); "
                        "fast: htdemucs_6s only; none: transcribe the input as-is")
    g.add_argument("--no-separate", action="store_true", help="same as --separation none")
    g.add_argument("--stem", default=d.stem, help="stem to transcribe (default guitar)")

    t = p.add_argument_group("transcription")
    t.add_argument("--engine", choices=["hrt", "basic-pitch"], default=d.engine,
                   help="hrt: high-resolution guitar model (default, most accurate); "
                        "basic-pitch: Spotify's general model")
    t.add_argument("--onset-threshold", type=float, default=None,
                   help="onset confidence (higher = fewer notes); default 0.4 hrt / 0.55 basic-pitch")
    t.add_argument("--frame-threshold", type=float, default=None,
                   help="basic-pitch frame confidence (higher = fewer notes)")
    t.add_argument("--min-note-ms", type=float, default=d.min_note_ms, help="drop shorter notes")
    t.add_argument("--min-velocity", type=float, default=d.min_velocity,
                   help="drop notes quieter than this (0..1)")
    t.add_argument("--min-relative-velocity", type=float, default=d.min_relative_velocity,
                   help="drop notes quieter than this fraction of the loudest note starting at "
                        "the same moment (removes stem bleed/overtones; 0 disables)")
    t.add_argument("--bpm", type=float, help="override detected tempo (assumes beat 1 at t=0)")

    tb = p.add_argument_group("tab")
    tb.add_argument("--tuning", default=d.tuning,
                    help=f"preset ({', '.join(TUNINGS)}) or notes low->high, e.g. 'D2 A2 D3 G3 B3 E4'")
    tb.add_argument("--capo", type=int, default=d.capo)
    tb.add_argument("--no-techniques", action="store_true",
                    help="don't detect bends, vibrato, slides, hammer-ons/pull-offs and muted strums")
    tb.add_argument("--position", choices=["auto", "open", "middle", "high"], default=d.position,
                    help="where on the neck to finger the notes (auto lets Musy choose)")
    tb.add_argument("--max-fret", type=int, default=d.max_fret)
    tb.add_argument("--subdivisions", type=int, choices=[2, 4], default=d.subdivisions,
                    help="grid steps per beat (4 = 16th notes, 2 = 8th notes)")
    tb.add_argument("--measures-per-line", type=int, default=d.measures_per_line)

    p.add_argument("--cookies-from-browser", metavar="BROWSER",
                   help="pass browser cookies to yt-dlp (helps when YouTube blocks the download)")
    p.add_argument("-q", "--quiet", action="store_true", help="don't print the tab to stdout")
    p.add_argument("--version", action="version", version=f"musy {__version__}")
    return p


def options_from_args(a: argparse.Namespace) -> Options:
    return Options(
        separation="none" if a.no_separate else a.separation, tuning=a.tuning, capo=a.capo,
        max_fret=a.max_fret, start=a.start, duration=a.duration,
        engine=a.engine, onset_threshold=a.onset_threshold, frame_threshold=a.frame_threshold,
        min_note_ms=a.min_note_ms, min_velocity=a.min_velocity,
        min_relative_velocity=a.min_relative_velocity, subdivisions=a.subdivisions,
        measures_per_line=a.measures_per_line, bpm=a.bpm, stem=a.stem, position=a.position,
        techniques=not a.no_techniques,
        cookies_from_browser=a.cookies_from_browser,
    )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    last = {"stage": None}

    def progress(stage: str, label: str, frac: float) -> None:
        if stage != last["stage"]:
            last["stage"] = stage
            _log(f"{label}…")

    try:
        result = run_pipeline(args.source, args.out, options_from_args(args), progress)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"error: {e}")
    song_dir = args.out / slug(result["title"])
    if not args.quiet:
        print((song_dir / "tab.txt").read_text())
    _log(f"{len(result['notes'])} notes, {len(result['chords'])} chord segments, "
         f"~{result['tempo']:.0f} BPM; done in {result['elapsed']:.0f}s -> {song_dir}")


if __name__ == "__main__":
    main()
