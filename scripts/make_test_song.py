"""Synthesize a short multi-instrument test song with a known guitar part.

Writes <out>/test_song.mp3 (full mix), <out>/test_song_guitar.wav (guitar only)
and <out>/test_song_truth.json (ground-truth guitar notes).

Guitar: Karplus-Strong plucked strings (single-note riff + chords)
Others: sine/saw bass, synthesized kick/snare/hi-hat, a soft organ pad.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

SR = 44100
BPM = 100
BEAT = 60 / BPM
RNG = np.random.default_rng(7)


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def pluck(midi, dur, sr=SR, brightness=0.5, decay=0.996):
    """Karplus-Strong string with a bit of pick attack and a body resonance."""
    n = int(dur * sr)
    period = sr / hz(midi)
    p = int(period)
    frac = period - p
    buf = RNG.uniform(-1, 1, p)
    # lowpass the excitation to control brightness
    for _ in range(int((1 - brightness) * 4)):
        buf = 0.5 * (buf + np.roll(buf, 1))
    out = np.zeros(n)
    prev = 0.0
    for i in range(n):
        j = i % p
        cur = buf[j]
        out[i] = cur
        nxt = buf[(j + 1) % p]
        # fractional-delay-ish averaging filter
        buf[j] = decay * ((1 - frac) * 0.5 * (cur + nxt) + frac * 0.5 * (cur + prev))
        prev = cur
    env = np.minimum(1.0, np.linspace(0, 1, n) * 400)  # 2.5 ms attack
    tail = np.ones(n)
    rel = int(0.03 * sr)
    tail[-rel:] = np.linspace(1, 0, rel)
    return out * env * tail


def bass_note(midi, dur):
    t = np.arange(int(dur * SR)) / SR
    f = hz(midi)
    x = 0.7 * np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t) + 0.1 * np.sin(6 * np.pi * f * t)
    env = np.exp(-t * 2.5) * np.minimum(1, t * 200)
    env[-int(0.02 * SR):] *= np.linspace(1, 0, int(0.02 * SR))
    return x * env


def kick():
    t = np.arange(int(0.35 * SR)) / SR
    f = 50 + 90 * np.exp(-t * 30)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9)


def snare():
    t = np.arange(int(0.25 * SR)) / SR
    noise = RNG.uniform(-1, 1, len(t)) * np.exp(-t * 18)
    tone = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25)
    return 0.6 * noise + 0.4 * tone


def hat():
    t = np.arange(int(0.06 * SR)) / SR
    x = RNG.uniform(-1, 1, len(t))
    x = np.diff(np.concatenate([[0], x]))  # crude highpass
    return x * np.exp(-t * 80) * 0.5


def pad(midis, dur):
    t = np.arange(int(dur * SR)) / SR
    x = sum(np.sin(2 * np.pi * hz(m) * t) + 0.3 * np.sin(4 * np.pi * hz(m) * t) for m in midis)
    env = np.minimum(1, t / 0.3) * np.minimum(1, (dur - t) / 0.3)
    return x * env / len(midis)


def place(track, sig, t, gain=1.0):
    i = int(t * SR)
    j = min(len(track), i + len(sig))
    track[i:j] += gain * sig[: j - i]


# Guitar part: (beat position, [midi pitches], duration in beats)
# Bars 1-2: single-note riff in A minor pentatonic; bars 3-4: chords; bars 5-6: riff again.
RIFF = [
    (0.0, [57], 0.5), (0.5, [60], 0.5), (1.0, [62], 0.5), (1.5, [64], 0.5),
    (2.0, [67], 0.75), (2.75, [64], 0.25), (3.0, [62], 1.0),
    (4.0, [57], 0.5), (4.5, [60], 0.5), (5.0, [62], 0.5), (5.5, [60], 0.5),
    (6.0, [57], 1.0), (7.0, [55], 1.0),
]
CHORDS = [
    (8.0, [45, 52, 57, 60, 64], 2.0),       # Am  (x02210)
    (10.0, [48, 52, 55, 60, 64], 2.0),      # C   (x32010)
    (12.0, [43, 47, 50, 55, 59, 67], 2.0),  # G   (320003)
    (14.0, [40, 47, 52, 55, 59, 64], 2.0),  # Em  (022000)
]
GUITAR = RIFF + CHORDS + [(b + 16.0, p, d) for b, p, d in RIFF]
BASS = [(0, 45), (2, 43), (4, 45), (6, 43), (8, 45), (10, 48), (12, 43), (14, 40), (16, 45), (18, 43), (20, 45), (22, 43)]
PADS = [(0, [69, 72, 76]), (8, [69, 72, 76]), (10, [67, 72, 76]), (12, [67, 71, 74]), (14, [67, 71, 76]), (16, [69, 72, 76])]
N_BEATS = 24
LEAD_IN = 0.5  # seconds of silence before beat 0


def build():
    total = int((LEAD_IN + (N_BEATS + 2) * BEAT) * SR)
    guitar = np.zeros(total)
    bass = np.zeros(total)
    drums = np.zeros(total)
    other = np.zeros(total)
    truth = []
    for beat, pitches, dur in GUITAR:
        t = LEAD_IN + beat * BEAT
        strum = 0.012 if len(pitches) > 1 else 0.0  # downstroke: low to high
        for k, m in enumerate(sorted(pitches)):
            sig = pluck(m, dur * BEAT + 0.05, brightness=0.6)
            place(guitar, sig, t + k * strum, 0.5 if len(pitches) > 1 else 0.8)
            truth.append({"start": t + k * strum, "end": t + dur * BEAT, "pitch": m})
    for beat, m in BASS:
        place(bass, bass_note(m, 2 * BEAT), LEAD_IN + beat * BEAT, 0.6)
    for b in range(N_BEATS):
        t = LEAD_IN + b * BEAT
        place(drums, kick() if b % 2 == 0 else snare(), t, 0.7 if b % 2 == 0 else 0.45)
        place(drums, hat(), t, 0.4)
        place(drums, hat(), t + BEAT / 2, 0.3)
    for i, (beat, ms) in enumerate(PADS):
        end = PADS[i + 1][0] if i + 1 < len(PADS) else N_BEATS
        place(other, pad(ms, (end - beat) * BEAT), LEAD_IN + beat * BEAT, 0.12)
    mix = guitar + bass + drums + other
    mix /= np.abs(mix).max() * 1.05
    return mix, guitar / (np.abs(guitar).max() * 1.05), truth


def write_wav(path, x):
    import soundfile as sf
    sf.write(str(path), np.stack([x, x], axis=1).astype(np.float32), SR, subtype="PCM_16")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mix, guitar, truth = build()
    wav = args.out / "test_song.wav"
    write_wav(wav, mix)
    write_wav(args.out / "test_song_guitar.wav", guitar)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-b:a", "192k",
                    str(args.out / "test_song.mp3")], check=True)
    wav.unlink()
    (args.out / "test_song_truth.json").write_text(json.dumps(
        {"bpm": BPM, "lead_in": LEAD_IN, "notes": truth}, indent=1))
    print(f"wrote {args.out}/test_song.mp3 ({len(mix) / SR:.1f}s), {len(truth)} guitar notes")


if __name__ == "__main__":
    main()
