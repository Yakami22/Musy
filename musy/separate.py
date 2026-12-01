"""Source separation with Demucs.

Two modes:
  fast  htdemucs_6s on the mix (the only pretrained Demucs model with a guitar stem)
  best  htdemucs_ft first removes drums, bass and vocals (it is much better at those),
        then htdemucs_6s splits what is left into guitar / piano / other.
        On the GuitarSet benchmark this raises guitar-stem SDR from 2.7 dB to 4.0 dB,
        at ~6x the compute (fine on a GPU, a few minutes per song on CPU).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable

MODES = ("best", "fast")
DEFAULT_MODE = "best"
Progress = Callable[[float], None]


def device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=4)
def _model(name: str, dev: str):
    from demucs.api import Separator
    return Separator(model=name, device=dev, shifts=1, overlap=0.25, progress=False)


def _with_progress(sep, progress: Progress | None, lo: float, hi: float):
    """Route Demucs' per-chunk callback into a 0..1 progress value mapped onto [lo, hi]."""
    if progress is None:
        sep.update_parameter(callback=None)
        return

    def cb(info: dict) -> None:
        if info.get("state") != "end":
            return
        n_models = max(info.get("models", 1), 1)
        frac_model = info["segment_offset"] / max(info["audio_length"], 1)
        frac = (info.get("model_idx_in_bag", 0) + frac_model) / n_models
        progress(lo + (hi - lo) * min(frac, 1.0))

    sep.update_parameter(callback=cb)


def separate(wav_path: Path, out_dir: Path, mode: str = DEFAULT_MODE,
             progress: Progress | None = None) -> dict[str, Path]:
    """Split `wav_path` into stems written as WAV into `out_dir`; returns name -> path."""
    from demucs.audio import save_audio

    if mode not in MODES:
        raise ValueError(f"unknown separation mode {mode!r} (choose from {MODES})")
    dev = device()
    six = _model("htdemucs_6s", dev)
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "fast":
        _with_progress(six, progress, 0.0, 1.0)
        _, stems = six.separate_audio_file(wav_path)
    else:
        ft = _model("htdemucs_ft", dev)
        _with_progress(ft, progress, 0.0, 0.8)
        _, first = ft.separate_audio_file(wav_path)
        _with_progress(six, progress, 0.8, 1.0)
        _, second = six.separate_tensor(first["other"], ft.samplerate)
        stems = {k: first[k] for k in ("drums", "bass", "vocals")}
        stems.update({k: second[k] for k in ("guitar", "piano", "other")})

    written = {}
    for name, audio in stems.items():
        path = out_dir / f"{name}.wav"
        save_audio(audio.cpu(), path, samplerate=six.samplerate)
        written[name] = path
    if progress:
        progress(1.0)
    return written
