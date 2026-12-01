"""Source separation with Demucs."""

from __future__ import annotations

from pathlib import Path

# htdemucs_6s is the only pretrained Demucs model with a dedicated guitar stem.
DEFAULT_MODEL = "htdemucs_6s"


def separate(wav_path: Path, out_dir: Path, model: str = DEFAULT_MODEL,
             shifts: int = 1, progress: bool = True) -> dict[str, Path]:
    """Split `wav_path` into stems and write each one as WAV into `out_dir`.

    Returns a mapping of stem name -> written file.
    """
    from demucs.api import Separator
    from demucs.audio import save_audio

    sep = Separator(model=model, shifts=shifts, progress=progress)
    _, stems = sep.separate_audio_file(wav_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, audio in stems.items():
        path = out_dir / f"{name}.wav"
        save_audio(audio, path, samplerate=sep.samplerate)
        written[name] = path
    return written
