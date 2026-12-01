"""High-resolution guitar transcription (Riley, Edwards & Dixon, ICASSP 2024 / ISMIR 2024).

The model is Kong et al.'s high-resolution piano transcription CRNN (onset/offset
regression + frame + velocity heads) trained on guitar. Weights: Hugging Face
`xavriley/midi-transcription-models` (MIT). Architecture + note decoding come
from the `piano_transcription_inference` package.

Checkpoints are loaded with torch's safe (weights-only) loader; the only extra
types allowed are the numpy array/dtype types the checkpoints store.
"""

from __future__ import annotations

import codecs
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = "xavriley/midi-transcription-models"
CHECKPOINTS = {"gaps": "guitar-gaps.pth", "fl": "guitar-fl.pth"}
SR = 16000
SEGMENT = SR * 10
BEGIN_NOTE = 21  # model outputs cover MIDI 21..108


def _safe_load(path: Path) -> dict:
    import torch
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:  # numpy < 2
        from numpy.core.multiarray import _reconstruct
    allowed = [(_reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray, np.dtype,
               codecs.encode] + [type(np.dtype(t)) for t in ("float32", "float64", "int32", "int64")]
    with torch.serialization.safe_globals(allowed):
        return torch.load(str(path), map_location="cpu", weights_only=True)


def checkpoint_path(name: str = "gaps") -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(REPO, CHECKPOINTS[name]))


@lru_cache(maxsize=2)
def _model(name: str, device: str):
    from piano_transcription_inference.models import Regress_onset_offset_frame_velocity_CRNN
    model = Regress_onset_offset_frame_velocity_CRNN(frames_per_second=100, classes_num=88)
    state = _safe_load(checkpoint_path(name))["model"]
    model.load_state_dict(state, strict=False)
    model.eval().to(device)
    return model


def _enframe(x: np.ndarray) -> np.ndarray:
    hop = SEGMENT // 2
    return np.stack([x[i:i + SEGMENT] for i in range(0, len(x) - SEGMENT + 1, hop)])


def _deframe(x: np.ndarray) -> np.ndarray:
    """(N, frames, 88) overlapping by half -> (frames_total, 88), keeping the middle halves."""
    if x.shape[0] == 1:
        return x[0]
    seg = x.shape[1] - 1  # model emits frames+1 per segment
    q = seg // 4
    parts = [x[0, :3 * q]] + [x[i, q:3 * q] for i in range(1, x.shape[0] - 1)] + [x[-1, q:]]
    return np.concatenate(parts, axis=0)


def activations(audio_path: Path, name: str = "gaps") -> dict[str, np.ndarray]:
    import librosa
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = _model(name, dev)
    audio, _ = librosa.load(str(audio_path), sr=SR, mono=True)
    n = len(audio)
    pad = int(np.ceil(n / SEGMENT)) * SEGMENT - n
    audio = np.concatenate([audio, np.zeros(pad, dtype=audio.dtype)])
    segs = _enframe(audio)
    outs: dict[str, list] = {}
    with torch.no_grad():
        for i in range(0, len(segs), 4):
            batch = torch.from_numpy(segs[i:i + 4]).float().to(dev)
            out = model(batch)
            for k, v in out.items():
                outs.setdefault(k, []).append(v.cpu().numpy())
    frames = int(n / SR * 100) + 1
    return {k: _deframe(np.concatenate(v))[:frames] for k, v in outs.items()}


def notes_from_activations(acts: dict[str, np.ndarray], onset_threshold: float = 0.3,
                           offset_threshold: float = 0.3, frame_threshold: float = 0.1):
    from piano_transcription_inference.utilities import RegressionPostProcessor
    pp = RegressionPostProcessor(100, classes_num=88, onset_threshold=onset_threshold,
                                 offset_threshold=offset_threshold, frame_threshold=frame_threshold,
                                 pedal_offset_threshold=0.2)
    events, _ = pp.output_dict_to_midi_events(dict(acts))
    return [(float(e["onset_time"]), float(e["offset_time"]), int(e["midi_note"]),
             float(e["velocity"]) / 127.0) for e in events]
