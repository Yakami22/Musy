"""Musy web server: a job API around the pipeline plus the single-page UI.

    musy-web [--host 0.0.0.0] [--port 7860]
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .pipeline import STAGES, Options, run as run_pipeline
from .tab import TUNINGS

STATIC = Path(__file__).parent / "static"
EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "test_song.mp3"
DEMOS_DIR = Path(__file__).resolve().parent.parent / "examples" / "demos"


def load_demos() -> list[dict]:
    f = DEMOS_DIR / "demos.json"
    if not f.exists():
        return []
    return [d for d in json.loads(f.read_text()) if (DEMOS_DIR / d["file"]).exists()]
WORK = Path(tempfile.gettempdir()) / "musy-jobs"
MAX_UPLOAD_MB = 150
MAX_SECONDS = 600
JOB_TTL = 6 * 3600
SAFE_FILES = {"tab.txt", "tab.alphatex", "guitar.mid", "notes.json", "mix.mp3", "guitar.wav"}
# mixer tracks, in display order
TRACKS = [("mix", "Recording"), ("vocals", "Vocals"), ("guitar", "Guitar"), ("bass", "Bass"), ("drums", "Drums"),
          ("piano", "Keys / piano"), ("other", "Other (horns, synths…)"),
          ("tabsynth", "Tab synth (guitar)"), ("click", "Click")]
TRACK_IDS = {t for t, _ in TRACKS}
_TRACK_FILE = re.compile(r"track_([a-z]+)\.mp3")
_STEM_FILE = re.compile(r"stem_([a-z]+)\.wav")


def _resolve(d: Path, name: str) -> Path | None:
    """Map a public file name to a path inside the job folder (None if not allowed)."""
    if name in SAFE_FILES:
        return d / name
    m = _TRACK_FILE.fullmatch(name)
    if m and m.group(1) in TRACK_IDS:
        return d / name
    m = _STEM_FILE.fullmatch(name)
    if m and m.group(1) in TRACK_IDS:
        return d / "stems" / f"{m.group(1)}.wav"
    return None


@dataclass
class Job:
    id: str
    source: str
    options: Options
    name: str
    status: str = "queued"          # queued | running | done | error
    stage: str = ""
    label: str = "Waiting in queue"
    progress: float = 0.0
    error: str = ""
    created: float = field(default_factory=time.time)
    started: float = 0.0
    finished: float = 0.0
    result: dict | None = None

    @property
    def dir(self) -> Path:
        return WORK / self.id

    def public(self, position: int | None) -> dict:
        now = time.time()
        return {
            "id": self.id, "name": self.name, "status": self.status, "stage": self.stage,
            "label": self.label, "progress": round(self.progress, 4), "error": self.error,
            "queue_position": position,
            "elapsed": round((self.finished or now) - self.started, 1) if self.started else 0,
            "result": self.result,
        }


class Worker:
    """Runs jobs one at a time (separation saturates the CPU/GPU anyway)."""

    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.q: queue.Queue[str] = queue.Queue()
        self.order: list[str] = []
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, job: Job) -> None:
        self.jobs[job.id] = job
        self.order.append(job.id)
        self.q.put(job.id)

    def position(self, job: Job) -> int | None:
        if job.status != "queued":
            return None
        waiting = [j for j in self.order if self.jobs.get(j) and self.jobs[j].status == "queued"]
        return waiting.index(job.id) + 1 if job.id in waiting else None

    def _loop(self) -> None:
        while True:
            job = self.jobs.get(self.q.get())
            if job is None:
                continue
            job.status, job.started = "running", time.time()

            def progress(stage: str, label: str, frac: float, job=job) -> None:
                job.stage, job.label, job.progress = stage, label, frac

            try:
                is_upload = not job.source.startswith(("http://", "https://"))
                result = run_pipeline(job.source, job.dir, job.options, progress, song_dir=job.dir,
                                      title=job.name if is_upload else None)
                job.label = "Preparing the mixer"
                result["tracks"] = _make_tracks(job.dir, result)
                result["files"] = sorted(p.name for p in job.dir.iterdir() if p.name in SAFE_FILES)
                job.result = _slim(result)
                job.status, job.progress, job.label = "done", 1.0, "Done"
            except Exception as e:  # report every failure to the UI
                traceback.print_exc()
                job.status, job.error = "error", _friendly(e)
            finally:
                job.finished = time.time()
                self._cleanup()

    def _cleanup(self) -> None:
        now = time.time()
        for jid, job in list(self.jobs.items()):
            if job.finished and now - job.finished > JOB_TTL:
                shutil.rmtree(job.dir, ignore_errors=True)
                self.jobs.pop(jid, None)
                if jid in self.order:
                    self.order.remove(jid)


def _slim(result: dict) -> dict:
    keep = ("title", "duration", "tempo", "beats_per_bar", "beat_source", "beats", "downbeat_phase",
            "first_bar", "tuning", "capo", "separation", "chords", "alphatex", "files", "elapsed",
            "subdivisions", "tracks", "tuning_cents", "engine", "position", "technique_counts",
            "sections", "learn", "key")
    out = {k: result[k] for k in keep if k in result}
    out["n_notes"] = len(result.get("notes", []))
    return out


def _friendly(e: Exception) -> str:
    msg = str(e) or e.__class__.__name__
    low = msg.lower()
    if "403" in msg or "sign in" in low or "confirm you" in low or "bot" in low:
        return ("YouTube refused the download from this server (it often blocks cloud servers). "
                "Download the audio yourself and upload the file instead.")
    if "ffmpeg" in low and "invalid data" in low:
        return "That file doesn't look like audio ffmpeg can read."
    return msg[:400]


def _ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def _write_click(beats: list[float], phase: int, bpb: int, duration: float, path: Path,
                 sr: int = 44100) -> None:
    """A metronome on the tracked beats: high blip on the downbeat, low on the others."""
    import numpy as np
    import soundfile as sf

    y = np.zeros(int(duration * sr) + sr, dtype=np.float32)
    t = np.arange(int(0.03 * sr)) / sr
    env = np.exp(-t * 120)
    hi, lo = np.sin(2 * np.pi * 1600 * t) * env, np.sin(2 * np.pi * 1000 * t) * env * 0.7
    for i, b in enumerate(beats):
        k = int(b * sr)
        blip = hi if (i - phase) % bpb == 0 else lo
        y[k:k + len(blip)] += blip[: max(0, len(y) - k)] * 0.6
    sf.write(str(path), np.stack([y, y], 1), sr)


def _make_tracks(d: Path, result: dict) -> list[dict]:
    """Compressed per-stem audio for the browser mixer (+ a click track and the full mix)."""
    stems = d / "stems"
    _ffmpeg(["-i", str(d / "mix.wav"), "-ac", "2", "-b:a", "160k", str(d / "mix.mp3")])
    stems.mkdir(exist_ok=True)
    if (stems / "guitar.wav").exists():
        shutil.copy(stems / "guitar.wav", d / "guitar.wav")
    elif not (stems / "drums.wav").exists():
        # no separation: the recording itself is the main track
        shutil.copy(d / "mix.wav", stems / "mix.wav")
    _write_click(result["beats"], result["downbeat_phase"], result["beats_per_bar"],
                 result["duration"], stems / "click.wav")
    tracks = []
    for tid, label in TRACKS:
        src = stems / f"{tid}.wav"
        if not src.exists():
            continue
        _ffmpeg(["-i", str(src), "-ac", "2", "-b:a", "160k", str(d / f"track_{tid}.mp3")])
        tracks.append({"id": tid, "label": label, "url": f"track_{tid}.mp3", "wav": f"stem_{tid}.wav"})
    return tracks


def create_app() -> FastAPI:
    app = FastAPI(title="Musy", version=__version__)
    worker = Worker()
    WORK.mkdir(parents=True, exist_ok=True)

    @app.get("/api/config")
    def config() -> dict:
        try:
            import torch
            gpu = torch.cuda.is_available()
        except Exception:
            gpu = False
        return {"version": __version__, "tunings": list(TUNINGS), "gpu": gpu,
                "stages": [{"id": s, "label": l} for s, l, _ in STAGES],
                "max_seconds": MAX_SECONDS, "max_upload_mb": MAX_UPLOAD_MB,
                "example": EXAMPLE.exists(), "demos": len(load_demos()), "cpus": os.cpu_count() or 2,
                # processing seconds per second of audio, measured on a T4 GPU and a 4-core CPU
                "speed": {"gpu": {"best": 0.3, "fast": 0.15, "none": 0.08},
                          "cpu4": {"best": 2.4, "fast": 0.9, "none": 0.35}}}

    demo_jobs: dict[tuple, str] = {}  # (demo, options...) -> finished/running job id

    @app.get("/api/demos")
    def demos() -> list[dict]:
        return [{**d, "audio": f"api/demos/{d['id']}/audio"} for d in load_demos()]

    @app.get("/api/demos/{demo_id}/audio")
    def demo_audio(demo_id: str) -> FileResponse:
        d = next((d for d in load_demos() if d["id"] == demo_id), None)
        if d is None:
            raise HTTPException(404, "no such demo")
        return FileResponse(DEMOS_DIR / d["file"], media_type="audio/mpeg")

    @app.post("/api/jobs")
    async def create_job(
        file: UploadFile | None = File(None),
        url: str = Form(""),
        example: bool = Form(False),
        demo: str = Form(""),
        separation: str = Form("best"),
        tuning: str = Form("standard"),
        capo: int = Form(0),
        start: float = Form(0.0),
        duration: float = Form(0.0),
        subdivisions: int = Form(4),
    ) -> JSONResponse:
        if separation not in ("best", "fast", "none"):
            raise HTTPException(400, "separation must be best, fast or none")
        if subdivisions not in (2, 4):
            raise HTTPException(400, "subdivisions must be 2 or 4")
        if not 0 <= capo <= 12:
            raise HTTPException(400, "capo must be between 0 and 12")
        demo_meta = next((d for d in load_demos() if d["id"] == demo), None) if demo else None
        if demo and demo_meta is None:
            raise HTTPException(404, "no such demo")
        cache_key = (demo, separation, tuning, capo, subdivisions) if demo_meta else None
        if cache_key and cache_key in demo_jobs:  # a demo already processed with these settings
            cached = worker.jobs.get(demo_jobs[cache_key])
            if cached is not None and cached.status != "error":
                return JSONResponse(cached.public(worker.position(cached)), status_code=200)
        jid = uuid.uuid4().hex[:12]
        jdir = WORK / jid
        jdir.mkdir(parents=True)
        url = url.strip()
        if file is not None and file.filename:
            suffix = Path(file.filename).suffix.lower()[:8] or ".audio"
            src = jdir / f"upload{suffix}"
            size = 0
            with src.open("wb") as fh:
                while chunk := await file.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_UPLOAD_MB << 20:
                        shutil.rmtree(jdir, ignore_errors=True)
                        raise HTTPException(413, f"file is larger than {MAX_UPLOAD_MB} MB")
                    fh.write(chunk)
            source, name = str(src), Path(file.filename).stem
        elif demo_meta is not None:
            source, name = str(DEMOS_DIR / demo_meta["file"]), demo_meta["title"]
        elif example and EXAMPLE.exists():
            source, name = str(EXAMPLE), "Demo song"
        elif url:
            if not url.startswith(("http://", "https://")):
                raise HTTPException(400, "the link must start with http:// or https://")
            source, name = url, url
        else:
            raise HTTPException(400, "upload a file or paste a link")
        dur = min(duration, MAX_SECONDS) if duration > 0 else MAX_SECONDS
        try:
            opts = Options(separation=separation, tuning=tuning, capo=capo,
                           start=start or None, duration=dur, subdivisions=subdivisions)
            from .tab import parse_tuning
            parse_tuning(tuning)
        except (ValueError, IndexError) as e:
            raise HTTPException(400, f"invalid option: {e}")
        job = Job(jid, source, opts, name)
        worker.submit(job)
        if cache_key:
            demo_jobs[cache_key] = jid
        return JSONResponse(job.public(worker.position(job)), status_code=201)

    @app.get("/api/jobs/{jid}")
    def get_job(jid: str) -> dict:
        job = worker.jobs.get(jid)
        if job is None:
            raise HTTPException(404, "job not found (results are kept for 6 hours)")
        return job.public(worker.position(job))

    def _done_job(jid: str) -> Job:
        job = worker.jobs.get(jid)
        if job is None or job.status != "done":
            raise HTTPException(404, "not found")
        return job

    @app.get("/api/jobs/{jid}/files/{name}")
    def get_file(jid: str, name: str) -> FileResponse:
        job = worker.jobs.get(jid)
        path = _resolve(job.dir, name) if job else None
        if path is None or not path.exists():
            raise HTTPException(404, "not found")
        title = (job.result or {}).get("title", "musy")
        streamed = name == "mix.mp3" or name.startswith("track_")
        return FileResponse(path, filename=None if streamed else f"{title} - {name}")

    @app.post("/api/jobs/{jid}/retab")
    def retab_job(jid: str, position: str = Body("auto", embed=True),
                  capo: int | None = Body(None, embed=True)) -> dict:
        """Re-finger the tab (neck position / capo) from the saved notes: instant, no audio work."""
        from .pipeline import retab
        job = _done_job(jid)
        if capo is not None and not 0 <= capo <= 12:
            raise HTTPException(400, "capo must be between 0 and 12")
        try:
            r = retab(job.dir, position, capo)
        except ValueError as e:
            raise HTTPException(400, str(e))
        job.result.update({k: r[k] for k in ("alphatex", "first_bar", "position", "capo", "learn")})
        return job.result

    @app.post("/api/jobs/{jid}/mix")
    def export_mix(jid: str, gains: dict[str, float] = Body(..., embed=True),
                   format: str = Body("mp3", embed=True)) -> FileResponse:
        """Render the user's mixer settings (track id -> gain 0..2) to one file."""
        job = _done_job(jid)
        if format not in ("mp3", "wav"):
            raise HTTPException(400, "format must be mp3 or wav")
        inputs = [(t, min(max(float(g), 0.0), 2.0)) for t, g in gains.items()
                  if t in TRACK_IDS and float(g) > 0 and (job.dir / "stems" / f"{t}.wav").exists()]
        if not inputs:
            raise HTTPException(400, "every track is muted")
        args, chains = [], []
        for i, (t, g) in enumerate(inputs):
            args += ["-i", str(job.dir / "stems" / f"{t}.wav")]
            chains.append(f"[{i}:a]volume={g:.3f}[a{i}]")
        mixed = "".join(f"[a{i}]" for i in range(len(inputs)))
        graph = ";".join(chains) + f";{mixed}amix=inputs={len(inputs)}:normalize=0,alimiter=limit=0.95[out]"
        out = job.dir / f"custom_mix.{format}"
        codec = ["-b:a", "256k"] if format == "mp3" else ["-c:a", "pcm_s16le"]
        _ffmpeg([*args, "-filter_complex", graph, "-map", "[out]", "-ac", "2", *codec, str(out)])
        title = (job.result or {}).get("title", "musy")
        return FileResponse(out, filename=f"{title} - custom mix.{format}")

    @app.get("/api/jobs/{jid}/stems.zip")
    def stems_zip(jid: str) -> FileResponse:
        import zipfile
        job = _done_job(jid)
        out = job.dir / "stems.zip"
        if not out.exists():
            tmp = out.with_suffix(".part")
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
                for t, _ in TRACKS:
                    p = job.dir / "stems" / f"{t}.wav"
                    if p.exists():
                        z.write(p, f"{t}.wav")
            tmp.rename(out)
        title = (job.result or {}).get("title", "musy")
        return FileResponse(out, filename=f"{title} - stems.zip")

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    ap = argparse.ArgumentParser(prog="musy-web", description="Run the Musy web app")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args(argv)
    print(f"Musy {__version__} on http://{args.host}:{args.port}", flush=True)
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
