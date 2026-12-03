"""Playing-technique detection: bends, vibrato, slides, hammer-ons/pull-offs and
muted ("dead", funk scratch) strums.

Works on the separated guitar stem after note transcription:
  * a fine pitch contour is tracked for every note on a 20-cent CQT grid, staying
    within a few semitones of the note so neighbouring chord tones are ignored;
  * bends, vibrato and slide-ins are read from the shape of that contour;
  * attack strength (spectral flux at the onset, relative to the song's typical
    picked attack) separates picked notes from legato hammer-ons/pull-offs and slides;
  * percussive onsets on the guitar stem with no pitched note are muted strums.

All thresholds are expressed in musical units (semitones, Hz, ms) and were tuned on
IDMT-SMT-Guitar / GuitarSet; see scripts/techniques_eval.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .transcribe import Note

SR = 22050
HOP = 256
BPO = 60                     # CQT bins per octave -> 20 cents per bin
FMIN_MIDI = 38               # D2: a little below the lowest standard-tuning note
N_BINS = BPO * 6             # 6 octaves: up to ~D8, covers every fretted fundamental
FPS = SR / HOP

# Thresholds in musical units. Tuned on IDMT-SMT-Guitar dataset 2 (two of its guitars) and
# checked on the third; see scripts/techniques_eval.py. Bends and vibrato favour precision:
# a wrong technique mark in a tab misleads more than a missing one.
PARAMS = {
    "bend_rise": 0.7,        # semitones of smooth rise within a note to call it a bend
    "bend_max_jump": 0.5,    # a real bend is continuous: larger frame-to-frame jumps = tracking error
    "chain_max_dur": 0.1,    # a bend the transcriber split into notes: first note this short...
    "chain_rise": 0.2,       # ...already rising this much, then +1/+2 semitones with no new pick
    "vib_depth": 0.2,        # semitones peak-to-peak
    "vib_cycles": 2.0,       # full oscillations
    "vib_irregularity": 0.3, # std/mean of half-periods
    "vib_rate": (3.0, 9.0),  # Hz
    "slide_max_dur": 0.12,   # slide = very short note handing over to a neighbour fret...
    "slide_steps": (1, 4),   # ...this many semitones away
    "slide_gap": 0.03,       # seconds
    "slide_dark": 3.0,       # the arriving note has less pick noise than a typical picked note
    "slide_in_min": 1.6,     # semitones covered by a slide into a note
    "legato_attack": 0.35,   # attack strength (vs typical picked note) below this...
    "legato_dark": -9.0,     # ...and less pick noise than this (dB vs typical) = legato
    "dead_strength": 0.55,   # unpitched onset strength (vs typical) for a muted strum
    "dead_decay": 0.5,       # muted strums die out: RMS 120 ms later below this fraction
}
VIB_RATE = PARAMS["vib_rate"]


@dataclass
class Analysis:
    cqt_db: np.ndarray        # (bins, frames)
    flux: np.ndarray          # onset strength per frame
    hf_db: np.ndarray         # energy above 2.5 kHz per frame, dB (pick noise)
    full_db: np.ndarray       # total energy per frame, dB
    rms: np.ndarray
    sal: np.ndarray | None = None  # basic-pitch pitch salience (bins x frames, 3 bins/semitone from A0)


def analyse_audio(path: Path) -> Analysis:
    import librosa

    y, _ = librosa.load(str(path), sr=SR, mono=True)
    # short CQT windows (filter_scale 0.3): fine enough in time to follow 6 Hz vibrato
    # and 50 ms slides; parabolic interpolation recovers the pitch precision
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(FMIN_MIDI),
                           n_bins=N_BINS, bins_per_octave=BPO, filter_scale=0.3))
    cdb = librosa.amplitude_to_db(C, ref=np.max)
    flux = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    P = np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP)) ** 2
    hf = librosa.fft_frequencies(sr=SR, n_fft=1024) > 2500
    hf_db = 10 * np.log10(P[hf].sum(axis=0) + 1e-12)
    full_db = 10 * np.log10(P.sum(axis=0) + 1e-12)
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    return Analysis(cdb, flux, hf_db, full_db, rms, salience(path))


def salience(path: Path) -> np.ndarray | None:
    """Spotify basic-pitch's pitch-salience map: trained to follow pitch through bends and
    vibrato while ignoring overtones and other notes. Same frame rate as our analysis."""
    try:
        import logging
        import warnings
        logging.getLogger().setLevel(logging.ERROR)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from basic_pitch import ICASSP_2022_MODEL_PATH
            from basic_pitch.inference import run_inference
            model = Path(ICASSP_2022_MODEL_PATH).parent / "nmp.onnx"
            return run_inference(str(path), str(model if model.exists() else ICASSP_2022_MODEL_PATH))[
                "contour"].T.astype(np.float32)
    except Exception:
        return None


def _frame(t: float) -> int:
    return int(round(t * FPS))


def pitch_contour(a: Analysis, note: Note, below: float = 3.0, above: float = 3.0,
                  source: str = "auto") -> np.ndarray:
    """Deviation (semitones) from the note's nominal pitch, one value per frame; NaN where
    the note isn't clearly audible. Tracks the strongest peak near the nominal pitch and
    then follows it with a continuity limit, so it can follow a bend or a slide.

    source: "sal" (basic-pitch salience, far fewer false bends; default when available)
    or "cqt" (our fine CQT)."""
    use_sal = a.sal is not None and source in ("auto", "sal")
    mat = a.sal if use_sal else a.cqt_db
    bpo, fmin = (36, 21) if use_sal else (BPO, FMIN_MIDI)
    f0, f1 = _frame(note.start), max(_frame(note.end), _frame(note.start) + 3)
    f1 = min(f1, mat.shape[1])
    if f1 - f0 < 3:
        return np.full(max(f1 - f0, 0), np.nan)
    centre = (note.pitch - fmin) * (bpo / 12)
    lo = int(max(0, centre - below * bpo / 12))
    hi = int(min(mat.shape[0] - 1, centre + above * bpo / 12))
    seg = mat[lo:hi + 1, f0:f1]
    n = seg.shape[1]
    out = np.full(n, np.nan)
    if seg.size == 0:
        return out
    # ignore weak bins: 30 dB below the note's peak (CQT) / a quarter of its salience
    floor = seg.max() * 0.25 if use_sal else seg.max() - 30.0
    step = 2 if use_sal else 3  # max bins per frame (~60-67 cents)
    # seed: the loudest frame within the first 120 ms, at the peak nearest the nominal pitch
    k0 = int(np.argmax(seg[:, : max(1, min(n, int(0.12 * FPS)))].max(axis=0)))
    prev = None
    for k in list(range(k0, n)) + list(range(k0 - 1, -1, -1)):
        if k == k0 - 1:
            prev = out[k0] if not np.isnan(out[k0]) else None
            prev = None if prev is None else (prev * bpo / 12 + centre - lo)
        col = seg[:, k]
        if prev is None:
            cand = range(len(col))
        else:  # follow the previous position, limited jump per frame
            cand = range(max(0, int(prev) - step), min(len(col), int(prev) + step + 1))
        cand = list(cand)
        if not cand:
            continue
        j = cand[int(np.argmax(col[cand]))]
        if col[j] < floor:
            continue
        # parabolic interpolation between neighbouring bins
        if 0 < j < len(col) - 1:
            a_, b_, c_ = col[j - 1], col[j], col[j + 1]
            denom = a_ - 2 * b_ + c_
            off = 0.5 * (a_ - c_) / denom if denom != 0 else 0.0
        else:
            off = 0.0
        pos = j + off
        out[k] = (pos + lo - centre) * 12 / bpo
        prev = pos
    return out


def _smooth(x: np.ndarray, frames: int) -> np.ndarray:
    good = ~np.isnan(x)
    if good.sum() < 2:
        return x
    xi = np.interp(np.arange(len(x)), np.flatnonzero(good), x[good])
    k = np.ones(frames) / frames
    return np.convolve(np.pad(xi, (frames // 2, frames - 1 - frames // 2), mode="edge"), k, mode="valid")


def vibrato(contour: np.ndarray, skip: float = 0.06) -> bool:
    """Regular oscillations of 3-9 Hz (see PARAMS for depth, cycles, regularity)."""
    if np.sum(~np.isnan(contour)) < 0.3 * FPS:
        return False
    x = _smooth(contour, 2)
    trend = _smooth(contour, int(0.3 * FPS))
    d = (x - trend)[int(skip * FPS):]
    if len(d) < 0.25 * FPS:
        return False
    depth = np.percentile(d, 95) - np.percentile(d, 5)
    if depth < PARAMS["vib_depth"]:
        return False
    crossings = np.flatnonzero(np.diff(np.sign(d)) != 0)
    if len(crossings) / 2 < PARAMS["vib_cycles"] or len(crossings) < 3:
        return False
    half = np.diff(crossings) / FPS
    rate = 1 / (2 * np.median(half))
    regular = np.std(half) / np.mean(half) <= PARAMS["vib_irregularity"]
    lo, hi = PARAMS["vib_rate"]
    return bool(lo <= rate <= hi and regular)


def shape(contour: np.ndarray) -> dict:
    """Classify the contour of one note: bend (+amount, release) and slide-in."""
    out = {"bend": 0.0, "release": False, "slide_in": 0, "start_shift": 0, "rise": 0.0}
    good = ~np.isnan(contour)
    if good.sum() < 4:
        return out
    x = _smooth(contour, 3)
    n = len(x)
    head = float(np.median(x[: max(2, int(0.04 * FPS))]))
    peak_i = int(np.argmax(x))
    peak = float(x[peak_i])
    body = float(np.median(x[int(n * 0.3):])) if n > 6 else peak
    # slide in: starts well away from the pitch and arrives quickly (fretted glide)
    arrive = np.flatnonzero(np.abs(x) < 0.4)
    if abs(head) >= PARAMS["slide_in_min"] and len(arrive) and arrive[0] / FPS < 0.12 and abs(body) < 0.4:
        out["slide_in"] = -1 if head < 0 else 1
        return out
    raw = contour[good]
    continuous = len(raw) < 3 or float(np.max(np.abs(np.diff(raw)))) <= PARAMS["bend_max_jump"]
    # bend up from the nominal pitch
    if peak - head >= PARAMS["bend_rise"] and peak_i / FPS >= 0.04 and continuous:
        out["bend"] = max(0.5, round((peak - head) * 2) / 2)
        out["release"] = bool(float(x[-1]) < peak - PARAMS["bend_rise"] and peak_i < n - 0.1 * FPS)
        return out
    out["rise"] = float(peak - head)
    # the transcriber labelled the bend target: the note starts below and rises to it
    if head <= -PARAMS["bend_rise"] and abs(body) < 0.5 and continuous:
        amount = round(-head * 2) / 2
        out.update(bend=amount, start_shift=-int(round(-head)))
    return out


def attack_strength(a: Analysis, t: float) -> float:
    f = _frame(t)
    lo, hi = max(0, f - 2), min(len(a.flux), f + 3)
    return float(a.flux[lo:hi].max()) if hi > lo else 0.0


def pick_brightness(a: Analysis, t: float) -> float:
    """dB of high-frequency energy relative to total energy at the attack: plectrum and
    fingernail attacks are bright; hammer-ons, pull-offs and slides are not."""
    f = _frame(t)
    lo, hi = max(0, f - 1), min(len(a.hf_db), f + 3)
    if hi <= lo:
        return -60.0
    return float(a.hf_db[lo:hi].max() - a.full_db[lo:hi].max())


def detect(stem: Path, notes: list[Note], analysis: Analysis | None = None) -> list[Note]:
    """Annotate `notes` with techniques (in place) and return them plus muted-strum notes."""
    import librosa

    if not notes:
        return notes
    a = analysis or analyse_audio(stem)
    attacks = np.array([attack_strength(a, n.start) for n in notes])
    typical = float(np.percentile(attacks, 70)) or 1.0
    bright = np.array([pick_brightness(a, n.start) for n in notes])
    bright_typical = float(np.percentile(bright, 70))

    starts = np.array([n.start for n in notes])
    notes = list(notes)
    for i, n in enumerate(notes):
        n.attack = float(attacks[i] / typical)
        n.pick_noise = float(bright[i] - bright_typical)  # dB vs a typical picked attack
        # chord tones within 3 semitones make the contour ambiguous: no bend/slide analysis
        simultaneous = [m for m in notes if m is not n and abs(m.start - n.start) < 0.05]
        crowded = any(abs(m.pitch - n.pitch) <= 3 for m in simultaneous)
        c = pitch_contour(a, n)
        skip = 0.06
        n.rise = 0.0
        if not crowded:
            s = shape(c)
            n.bend, n.release, n.slide_in = s["bend"], s["release"], s["slide_in"]
            n.rise = s["rise"]
            if s["start_shift"]:
                n.pitch += s["start_shift"]
            if n.bend:  # vibrato is judged after the bend has arrived, not on the ramp
                skip = (int(np.nanargmax(c)) / FPS) + 0.03
        n.vibrato = vibrato(c, skip)

    P = PARAMS

    def alone(n: Note) -> bool:
        return not any(m is not n and abs(m.start - n.start) < 0.05 for m in notes)

    def no_new_pick(n: Note) -> bool:
        # both quieter onset and no plectrum noise (funk's lightly picked notes are soft but bright)
        return n.attack < P["legato_attack"] and n.pick_noise < P["legato_dark"]

    # 1. bends the transcriber split into several notes: a very short, rising note followed
    #    by +1/+2 semitones without a new pick -> one bent note (absorbs the whole chain)
    notes.sort(key=lambda x: x.start)
    merged: list[Note] = []
    for n in notes:
        host = merged[-1] if merged else None
        if (host is not None and alone(host) and alone(n) and not n.dead
                and 0 <= n.start - host.end < 0.05 and not host.slide_in
                and 1 <= n.pitch - (host.pitch + round(host.bend)) <= 2
                and (host.bend or (host.end - host.start < P["chain_max_dur"] and host.rise >= P["chain_rise"]))
                and not (n.pick_noise > -3 and n.attack > 0.9)):
            host.bend = float(n.pitch - host.pitch) + max(0.0, n.bend)
            host.end = n.end
            host.vibrato = host.vibrato or n.vibrato
            host.release = n.release
            continue
        merged.append(n)
    notes = merged

    # 2. remove notes the transcriber added in the middle of a bend: starting during the bent
    #    note, at its bent pitch, without a real attack
    keep: list[Note] = []
    for n in notes:
        host = next((h for h in keep if h.bend and h.start < n.start < h.end + 0.05
                     and 0 < n.pitch - h.pitch <= round(h.bend) + 1 and no_new_pick(n)), None)
        if host is None:
            keep.append(n)
        else:
            host.end = max(host.end, n.end)
    notes = keep

    # 3. legato into a note right after another one: slide (short note handing over to a
    #    nearby fret, or an audible glide), else hammer-on / pull-off when there's no new pick
    singles = sorted((n for n in notes if alone(n)), key=lambda x: x.start)
    for prev, n in zip(singles, singles[1:]):
        gap = n.start - prev.end
        step = n.pitch - prev.pitch
        lo, hi = P["slide_steps"]
        if (prev.end - prev.start < P["slide_max_dur"] and gap < P["slide_gap"]
                and lo <= abs(step) <= hi and not prev.bend
                and n.pick_noise < P["slide_dark"]):  # fast picked runs have a new pick per note
            n.legato, n.slide_dir = "slide", (1 if step > 0 else -1)
            continue
        if gap < 0.06 and 1 <= abs(step) <= 7 and no_new_pick(n) and not n.slide_in:
            c = pitch_contour(a, Note(max(prev.start, prev.end - 0.08), prev.end + 0.02, prev.pitch, 1.0),
                              below=8, above=8)
            tail = c[~np.isnan(c)]
            glides = len(tail) >= 3 and abs(tail[-1] - tail[0]) >= 1.0 and np.sign(tail[-1] - tail[0]) == np.sign(step)
            n.legato = "slide" if glides else ("hammer" if step > 0 else "pull")
            n.slide_dir = 1 if step > 0 else -1

    # muted strums: clear percussive onsets with no pitched note nearby
    onsets = librosa.onset.onset_detect(onset_envelope=a.flux, sr=SR, hop_length=HOP, units="time",
                                        backtrack=False)
    dead = []
    for t in onsets:
        if np.min(np.abs(starts - t)) < 0.06:
            continue
        if attack_strength(a, t) / typical < P["dead_strength"]:
            continue
        f = _frame(t)
        # muted: energy dies quickly (no sustained pitch)
        later = a.rms[min(len(a.rms) - 1, f + int(0.12 * FPS))]
        if later > P["dead_decay"] * a.rms[min(len(a.rms) - 1, f + 1)]:
            continue
        dead.append(Note(float(t), float(t) + 0.08, -1, 0.6, dead=True))
    notes = sorted(notes + dead, key=lambda x: (x.start, x.pitch))
    return notes
