"""Audio -> note events (Spotify's basic-pitch) and beat tracking (librosa)."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Note:
    start: float      # seconds
    end: float        # seconds
    pitch: int        # MIDI note number
    velocity: float   # 0..1 amplitude estimate from the model


def midi_to_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def transcribe(audio_path: Path, low_midi: int, high_midi: int,
               onset_threshold: float = 0.5, frame_threshold: float = 0.3,
               min_note_ms: float = 80.0, min_velocity: float = 0.15) -> list[Note]:
    """Polyphonic transcription limited to the pitch range a guitar can play."""
    # basic-pitch warns loudly about the TF/CoreML backends we deliberately don't install.
    logging.getLogger().setLevel(logging.ERROR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import predict

        # basic-pitch's default model format depends on the platform (TFLite on Linux/py3.10),
        # and tflite-runtime breaks with numpy 2; the bundled ONNX model works everywhere.
        model_path = Path(ICASSP_2022_MODEL_PATH).parent / "nmp.onnx"
        if not model_path.exists():
            model_path = ICASSP_2022_MODEL_PATH
        _, _, events = predict(
            str(audio_path),
            model_path,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length=min_note_ms,
            minimum_frequency=midi_to_hz(low_midi - 0.5),
            maximum_frequency=midi_to_hz(high_midi + 0.5),
            melodia_trick=True,
        )
    notes = [Note(float(s), float(e), int(p), float(a)) for s, e, p, a, _ in events]
    notes = [n for n in notes if low_midi <= n.pitch <= high_midi and n.velocity >= min_velocity]
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def drop_quiet_simultaneous(notes: list[Note], min_relative: float = 0.7,
                            window: float = 0.06) -> list[Note]:
    """Remove notes much quieter than the loudest note starting at (almost) the same time.

    Separated stems leak other instruments (pads, keys) and overtones; basic-pitch
    tends to re-trigger those leaked pitches on every real guitar onset, at lower
    amplitude than the actual guitar note.
    """
    if min_relative <= 0:
        return notes
    starts = np.array([n.start for n in notes])
    kept = []
    for n in notes:
        near = np.abs(starts - n.start) < window
        loudest = max(m.velocity for m, ok in zip(notes, near) if ok)
        if n.velocity >= min_relative * loudest:
            kept.append(n)
    return kept


def track_beats(audio_path: Path) -> tuple[float, np.ndarray]:
    """Return (tempo in BPM, beat times in seconds)."""
    import librosa

    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    tempo, frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    beats = librosa.frames_to_time(frames, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])
    return tempo, beats
