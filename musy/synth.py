"""Render the transcribed guitar part as audio with a plucked-string model.

Karplus-Strong waveguide with a fractional, time-varying delay, so the pitch can move
during a note: bends, vibrato and slides are heard, not just drawn. Muted strums are
short, heavily damped plucks on three strings. Rendered on the recording's own
timeline, so it plays in sync with the separated stems in the mixer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 44100

try:
    from numba import njit
except ImportError:  # pure-Python fallback (slow but correct)
    def njit(*args, **kwargs):
        def wrap(f):
            return f
        return wrap(args[0]) if args and callable(args[0]) else wrap


@njit(cache=True)
def _pluck(freqs: np.ndarray, excitation: np.ndarray, decay: float, brightness: float) -> np.ndarray:
    """One string: `freqs` is the frequency for every output sample."""
    n = len(freqs)
    size = 4096
    buf = np.zeros(size)
    out = np.zeros(n)
    # fill the delay line with the excitation (a pick or a soft finger)
    period0 = SR / freqs[0]
    m = min(len(excitation), size)
    for i in range(m):
        buf[i] = excitation[i]
    w = int(period0)
    last = 0.0
    for t in range(n):
        delay = SR / freqs[t] - 0.5  # the loss filter adds half a sample of delay
        r = w - delay
        while r < 0:
            r += size
        i0 = int(r)
        frac = r - i0
        a = buf[i0 % size]
        b = buf[(i0 + 1) % size]
        y = a * (1 - frac) + b * frac
        # loss filter: one-pole lowpass (brightness) and a decay factor
        filt = brightness * y + (1 - brightness) * last
        last = filt
        buf[w % size] = decay * filt
        out[t] = y
        w += 1
    return out


def _contour(note: dict, n: int) -> np.ndarray:
    """Pitch (MIDI, fractional) for each sample of the note, with its techniques."""
    t = np.arange(n) / SR
    p = np.full(n, float(note["pitch"]))
    bend = float(note.get("bend") or 0)
    if bend:
        rise = np.clip((t - 0.04) / 0.12, 0, 1)          # bend up over 120 ms
        p += bend * rise
        if note.get("release"):
            back = np.clip((t - 0.65 * t[-1]) / 0.12, 0, 1)
            p -= bend * back
    if note.get("vibrato"):
        p += 0.25 * np.sin(2 * np.pi * 5.5 * t) * np.clip((t - 0.12) / 0.1, 0, 1)
    si = int(note.get("slide_in") or 0)
    if si:
        p += si * 2.0 * np.clip(1 - t / 0.06, 0, 1)  # start 2 semitones below (-1) or above (+1)
    return p


def render(notes: list[dict], duration: float, seed: int = 0) -> np.ndarray:
    """Stereo float32 audio of the part. `notes` are notes.json dicts (seconds, MIDI pitch)."""
    rng = np.random.default_rng(seed)
    total = int((duration + 1.0) * SR)
    mix = np.zeros(total)
    for note in notes:
        start = int(note["start"] * SR)
        if start >= total:
            continue
        if note.get("dead") or note.get("pitch", -1) < 0:
            # a muted strum: three very short, damped plucks with a noisy attack
            for k, pitch in enumerate((50, 55, 59)):
                n = int(0.09 * SR)
                exc = rng.uniform(-1, 1, 300) * np.linspace(1, 0, 300)
                y = _pluck(np.full(n, 440 * 2 ** ((pitch - 69) / 12)), exc, 0.90, 0.35)
                y *= np.exp(-np.arange(n) / (0.018 * SR))
                s = start + int(k * 0.004 * SR)
                mix[s:s + n] += 0.35 * y[: max(0, total - s)]
            continue
        dur = max(0.08, note["end"] - note["start"])
        n = int((dur + 0.12) * SR)
        freqs = 440 * 2 ** ((_contour(note, n) - 69) / 12)
        legato = note.get("legato") in ("hammer", "pull", "slide")
        period = int(SR / freqs[0])
        if legato:  # fretting hand only: a soft, rounded excitation
            exc = np.sin(np.linspace(0, np.pi, period)) * 0.6
        else:       # a pick: broadband noise, slightly smoothed
            exc = rng.uniform(-1, 1, period)
            exc = np.convolve(exc, [0.5, 0.5], mode="same")
        # low strings ring longer; damping is per sample so it depends on the frequency
        decay = float(np.clip(1 - 0.9 / (freqs[0] * 1.4), 0.985, 0.9994))
        y = _pluck(freqs, exc.astype(np.float64), decay, 0.55)
        env = np.ones(n)
        rel = int(0.08 * SR)
        env[-rel:] = np.linspace(1, 0, rel)  # the fretting hand lets go
        vel = 0.45 + 0.4 * float(note.get("velocity", 0.7))
        end = min(total, start + n)
        mix[start:end] += (vel * y * env)[: end - start]
    mix = _body(mix)
    peak = np.abs(mix).max()
    if peak > 0:
        mix = mix / peak * 0.8
    return np.stack([mix, mix], axis=1).astype(np.float32)[: int(duration * SR)]


def _body(x: np.ndarray) -> np.ndarray:
    """A light 'guitar body': a low-mid resonance and a gentle high cut."""
    from scipy.signal import butter, lfilter

    b, a = butter(2, [90 / (SR / 2), 260 / (SR / 2)], btype="band")
    body = lfilter(b, a, x)
    b2, a2 = butter(2, 5500 / (SR / 2), btype="low")
    return lfilter(b2, a2, x + 0.6 * body)


def write(notes: list[dict], duration: float, path: Path) -> Path:
    import soundfile as sf
    sf.write(str(path), render(notes, duration), SR)
    return path
