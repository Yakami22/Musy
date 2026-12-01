"""Web UI for musy (Gradio). Run with `musy-web` or `python -m musy.web`."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import gradio as gr

from .cli import build_parser, run
from .tab import TUNINGS

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
WORK_ROOT = Path(tempfile.gettempdir()) / "musy-web"
MAX_SECONDS = 180

CSS = """
#tab textarea { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
                font-size: 13px !important; line-height: 1.35 !important; white-space: pre !important;
                overflow-x: auto !important; }
"""

INTRO = """
# 🎸 Musy: song to guitar tab
Upload an MP3 **or** paste a YouTube link. Musy separates the instruments with **Demucs**,
transcribes the guitar track with **basic-pitch**, and writes tablature.
Separation runs on CPU, so roughly 20–60 s for a 30 s clip. Treat the result as a draft to correct by ear.
"""


def _cleanup_old(max_age_s: float = 3600) -> None:
    if not WORK_ROOT.exists():
        return
    now = time.time()
    for d in WORK_ROOT.iterdir():
        if d.is_dir() and now - d.stat().st_mtime > max_age_s:
            shutil.rmtree(d, ignore_errors=True)


def process(audio_file, url, start, duration, tuning, capo, sensitivity, grid, separate,
            progress=gr.Progress()):
    url = (url or "").strip()
    if not audio_file and not url:
        raise gr.Error("Upload an audio file or paste a YouTube link first.")
    _cleanup_old()
    job = WORK_ROOT / uuid.uuid4().hex[:12]
    job.mkdir(parents=True)

    argv = [audio_file if audio_file else url, "-o", str(job), "-q",
            "--tuning", tuning, "--capo", str(int(capo)),
            "--start", str(float(start or 0)),
            "--duration", str(min(float(duration or MAX_SECONDS), MAX_SECONDS)),
            "--subdivisions", "4" if grid == "16th notes" else "2"]
    # sensitivity 1..10 -> onset threshold 0.75..0.30 (higher sensitivity = more notes)
    onset = 0.75 - (float(sensitivity) - 1) * 0.05
    argv += ["--onset-threshold", f"{onset:.2f}"]
    if not separate:
        argv.append("--no-separate")

    progress(0.05, desc="Loading audio" if audio_file else "Downloading")
    try:
        progress(0.2, desc="Separating instruments & transcribing (slowest step)")
        song_dir = run(build_parser().parse_args(argv))
    except SystemExit as e:
        raise gr.Error(str(e))
    except Exception as e:  # yt-dlp / ffmpeg / model errors
        msg = str(e)
        if "403" in msg or "Sign in" in msg or "bot" in msg.lower():
            msg = ("YouTube refused the download from this server (it often blocks cloud IPs). "
                   "Download the audio yourself and upload the file instead.")
        raise gr.Error(msg[:500])
    progress(1.0, desc="Done")

    stem = song_dir / "stems" / "guitar.wav"
    tab = (song_dir / "tab.txt").read_text()
    files = [str(p) for p in (song_dir / "tab.txt", song_dir / "guitar.mid", song_dir / "notes.json")
             if p.exists()]
    return tab, (str(stem) if stem.exists() else None), files


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Musy: song to guitar tab") as app:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column(scale=1):
                audio = gr.Audio(label="Audio file (mp3, wav, m4a, ...)", type="filepath",
                                 sources=["upload"])
                url = gr.Textbox(label="…or YouTube link",
                                 placeholder="https://www.youtube.com/watch?v=...")
                with gr.Row():
                    start = gr.Number(label="Start (s)", value=0, minimum=0)
                    duration = gr.Slider(label="Length (s)", minimum=5, maximum=MAX_SECONDS,
                                         value=30, step=5)
                with gr.Accordion("Options", open=False):
                    tuning = gr.Dropdown(label="Tuning", choices=list(TUNINGS), value="standard",
                                         allow_custom_value=True,
                                         info="Preset, or notes low→high like 'D2 A2 D3 G3 B3 E4'")
                    capo = gr.Slider(label="Capo", minimum=0, maximum=12, step=1, value=0)
                    sensitivity = gr.Slider(label="Note sensitivity", minimum=1, maximum=10,
                                            step=1, value=6,
                                            info="Higher = more notes (and more false ones)")
                    grid = gr.Radio(label="Rhythm grid", choices=["16th notes", "8th notes"],
                                    value="16th notes")
                    separate = gr.Checkbox(label="Separate instruments first (turn off for a "
                                                 "solo guitar recording)", value=True)
                go = gr.Button("Make tab", variant="primary")
                example = EXAMPLES_DIR / "test_song.mp3"
                if example.exists():
                    gr.Examples([[str(example)]], inputs=[audio],
                                label="Try the 16 s demo song (synthetic riff + chords)")
            with gr.Column(scale=2):
                tab = gr.Textbox(label="Tab", lines=26, max_lines=60, elem_id="tab",
                                 buttons=["copy"])
                stem = gr.Audio(label="Separated guitar track", type="filepath")
                files = gr.File(label="Downloads (tab.txt, guitar.mid, notes.json)",
                                file_count="multiple")
        go.click(process, [audio, url, start, duration, tuning, capo, sensitivity, grid, separate],
                 [tab, stem, files], concurrency_limit=1)
    return app


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="musy-web", description="Run the Musy web UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    args = ap.parse_args(argv)
    app = build_app()
    app.queue(default_concurrency_limit=1, max_size=20)
    app.launch(server_name=args.host, server_port=args.port, share=args.share, css=CSS,
               theme=gr.themes.Soft(), allowed_paths=[str(WORK_ROOT), str(EXAMPLES_DIR)])


if __name__ == "__main__":
    main()
