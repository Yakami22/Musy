"""Audio -> note events.

Engines:
  hrt          high-resolution guitar transcription (Riley et al. 2024), default
  basic-pitch  Spotify basic-pitch (ONNX), fallback when the model can't be loaded
"""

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
    pitch: int        # MIDI note number (-1 for a muted/dead strum)
    velocity: float   # 0..1 amplitude estimate from the model
    # playing techniques (filled by musy.techniques)
    bend: float = 0.0       # semitones bent up from `pitch` (0.5 = half step, 1 = whole...)
    release: bool = False   # the bend comes back down
    vibrato: bool = False
    slide_in: int = 0       # -1 slides in from below, +1 from above
    legato: str = ""        # "hammer", "pull" or "slide" from the previous note
    slide_dir: int = 0      # for legato slides: +1 up, -1 down
    dead: bool = False      # muted (x) strum
    attack: float = 1.0     # attack strength relative to a typical picked note
    pick_noise: float = 0.0  # attack brightness in dB vs a typical picked note (pick noise)
    rise: float = 0.0        # pitch rise within the note (semitones), used to find split bends


def midi_to_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


ENGINES = ("hrt", "basic-pitch")


def transcribe(audio_path: Path, low_midi: int, high_midi: int, engine: str = "hrt",
               onset_threshold: float | None = None, frame_threshold: float | None = None,
               min_note_ms: float = 80.0, min_velocity: float = 0.15) -> list[Note]:
    """Polyphonic transcription limited to the pitch range a guitar can play."""
    if engine == "hrt":
        try:
            return _transcribe_hrt(audio_path, low_midi, high_midi,
                                   0.4 if onset_threshold is None else onset_threshold, min_velocity)
        except Exception as e:  # missing package / weights unreachable: fall back
            logging.getLogger(__name__).warning("high-res model unavailable (%s); using basic-pitch", e)
    return _transcribe_basic_pitch(audio_path, low_midi, high_midi,
                                   0.55 if onset_threshold is None else onset_threshold,
                                   0.4 if frame_threshold is None else frame_threshold,
                                   min_note_ms, min_velocity)


def _transcribe_hrt(audio_path: Path, low_midi: int, high_midi: int, onset_threshold: float,
                    min_velocity: float) -> list[Note]:
    from . import hrt
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        acts = hrt.activations(audio_path, "fl")
    notes = [Note(s, e, p, v) for s, e, p, v in hrt.notes_from_activations(acts, onset_threshold)]
    notes = [n for n in notes if low_midi <= n.pitch <= high_midi and n.velocity >= min_velocity]
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def _transcribe_basic_pitch(audio_path: Path, low_midi: int, high_midi: int,
                            onset_threshold: float, frame_threshold: float,
                            min_note_ms: float, min_velocity: float) -> list[Note]:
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


def estimate_tuning(audio_path: Path) -> float:
    """Deviation of the recording from A440 in cents (e.g. +30 = 30 cents sharp)."""
    import librosa

    y, sr = librosa.load(str(audio_path), sr=22050, mono=True, duration=240)
    if not np.any(y):
        return 0.0
    return float(librosa.estimate_tuning(y=y, sr=sr, bins_per_octave=12) * 100)


def retuned_copy(audio_path: Path, cents: float, out: Path) -> float:
    """Write a copy shifted by -cents (via resampling) and return the time-stretch factor.

    Resampling shifts pitch and duration together; note times from the copy must be
    divided by the returned factor to land back on the original timeline."""
    import librosa
    import soundfile as sf

    y, sr = librosa.load(str(audio_path), sr=None, mono=True)
    factor = 2 ** (cents / 1200)
    y2 = librosa.resample(y, orig_sr=sr, target_sr=int(round(sr * factor)))
    sf.write(str(out), y2, sr)
    return factor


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
