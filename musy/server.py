"""Musy web server: a job API around the pipeline plus the single-page UI.

    musy-web [--host 0.0.0.0] [--port 7860]
"""

from __future__ import annotations

import argparse
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .pipeline import STAGES, Options, run as run_pipeline
from .tab import TUNINGS

STATIC = Path(__file__).parent / "static"
EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "test_song.mp3"
WORK = Path(tempfile.gettempdir()) / "musy-jobs"
MAX_UPLOAD_MB = 150
MAX_SECONDS = 600
JOB_TTL = 6 * 3600
SAFE_FILES = {"tab.txt", "tab.alphatex", "guitar.mid", "notes.json", "mix.mp3", "guitar.mp3",
              "backing.mp3", "guitar.wav"}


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
                _make_previews(job.dir)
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
            "subdivisions")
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


def _make_previews(d: Path) -> None:
    """Compressed audio for the browser: full mix, guitar only, everything but guitar."""
    stems = d / "stems"

    def enc(inputs: list[Path], out: Path) -> None:
        inputs = [p for p in inputs if p.exists()]
        if not inputs:
            return
        cmd = ["ffmpeg", "-y", "-loglevel", "error"]
        for p in inputs:
            cmd += ["-i", str(p)]
        if len(inputs) > 1:
            cmd += ["-filter_complex", f"amix=inputs={len(inputs)}:normalize=0"]
        cmd += ["-ac", "2", "-b:a", "160k", str(out)]
        subprocess.run(cmd, check=True)

    enc([d / "mix.wav"], d / "mix.mp3")
    if (stems / "guitar.wav").exists():
        enc([stems / "guitar.wav"], d / "guitar.mp3")
        enc([stems / f"{k}.wav" for k in ("drums", "bass", "vocals", "piano", "other")], d / "backing.mp3")
        shutil.copy(stems / "guitar.wav", d / "guitar.wav")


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
                "example": EXAMPLE.exists()}

    @app.post("/api/jobs")
    async def create_job(
        file: UploadFile | None = File(None),
        url: str = Form(""),
        example: bool = Form(False),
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
        return JSONResponse(job.public(worker.position(job)), status_code=201)

    @app.get("/api/jobs/{jid}")
    def get_job(jid: str) -> dict:
        job = worker.jobs.get(jid)
        if job is None:
            raise HTTPException(404, "job not found (results are kept for 6 hours)")
        return job.public(worker.position(job))

    @app.get("/api/jobs/{jid}/files/{name}")
    def get_file(jid: str, name: str) -> FileResponse:
        job = worker.jobs.get(jid)
        if job is None or name not in SAFE_FILES:
            raise HTTPException(404, "not found")
        path = job.dir / name
        if not path.exists():
            raise HTTPException(404, "not found")
        title = (job.result or {}).get("title", "musy")
        download_name = f"{title} - {name}" if name not in ("mix.mp3", "guitar.mp3", "backing.mp3") else None
        return FileResponse(path, filename=download_name)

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
