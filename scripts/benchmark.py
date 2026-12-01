"""Benchmark musy against GuitarSet (real guitar with string/fret annotations).

GuitarSet: https://zenodo.org/records/3371780 (CC BY 4.0). Unzip `annotation.zip`
and `audio_mono-mic.zip` into one folder, then:

    python scripts/benchmark.py build  <guitarset_dir> <bench_dir>     # make the mixes
    python scripts/benchmark.py build-egset <egset12_dir> <bench_dir>  # real pieces + official tabs
    python scripts/benchmark.py run    <bench_dir> <out_dir> [musy args...]
    python scripts/benchmark.py score  <bench_dir> <out_dir>

`build` mixes 20 s of each selected guitar take with backing tracks aligned to
the annotated beats and chords: drums, bass on chord roots, an organ pad and
brass-like stabs (the hardest case for separation, as in funk/soul records).
`score` reports guitar-stem SDR, note F1, tab F1 (string also correct),
chord accuracy and bar alignment.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SR = 44100
SECONDS = 20.0
TAKES = [  # (GuitarSet file stem, start second)
    "00_Funk1-114-Ab_comp", "01_Funk2-119-G_comp", "02_Funk3-98-A_comp",
    "03_Funk1-114-Ab_solo", "04_Rock1-90-C#_comp", "05_BN2-131-B_comp",
    "00_SS1-68-E_comp", "02_Jazz1-200-B_solo",
]
RNG = np.random.default_rng(3)
PC = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6,
      "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}


# ----------------------------------------------------------------------------- annotations

def load_jams(path: Path) -> dict:
    j = json.loads(path.read_text())
    notes, chords, beats = [], [], []
    for ann in j["annotations"]:
        ns = ann["namespace"]
        if ns == "note_midi":
            s = int(ann["annotation_metadata"]["data_source"])
            for d in ann["data"]:
                notes.append({"start": d["time"], "end": d["time"] + d["duration"],
                              "pitch": int(round(d["value"])), "string": s})
        elif ns == "chord":
            chords.append([(d["time"], d["duration"], d["value"]) for d in ann["data"]])
        elif ns == "beat_position":
            beats = [(d["time"], d["value"]["position"], d["value"]["measure"]) for d in ann["data"]]
    tuning = [40, 45, 50, 55, 59, 64]
    for n in notes:
        n["fret"] = n["pitch"] - tuning[n["string"]]
    # GuitarSet has an "instructed" and a "performed" chord annotation; use the first
    return {"notes": sorted(notes, key=lambda n: n["start"]), "chords": chords[0] if chords else [],
            "beats": beats}


def chord_pcs(label: str) -> tuple[int, list[int]]:
    """'A:min7' -> (root pc, chord tone pcs)."""
    if label in ("N", "X"):
        return -1, []
    root, _, qual = label.partition(":")
    r = PC[root]
    q = qual.split("/")[0] or "maj"
    tones = {"maj": [0, 4, 7], "min": [0, 3, 7], "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11],
             "min7": [0, 3, 7, 10], "hdim7": [0, 3, 6, 10], "dim": [0, 3, 6], "sus4": [0, 5, 7],
             "dim7": [0, 3, 6, 9], "aug": [0, 4, 8], "9": [0, 4, 7, 10, 2]}.get(q, [0, 4, 7])
    return r, [(r + t) % 12 for t in tones]


# ----------------------------------------------------------------------------- synthesis

def hz(m):
    return 440.0 * 2 ** ((np.asarray(m) - 69) / 12)


def place(track, sig, t):
    i = int(t * SR)
    if i >= len(track) or i + len(sig) <= 0:
        return
    j = min(len(track), i + len(sig))
    track[max(i, 0):j] += sig[max(0, -i): j - i]


def kick():
    t = np.arange(int(0.35 * SR)) / SR
    return np.sin(2 * np.pi * np.cumsum(50 + 90 * np.exp(-t * 30)) / SR) * np.exp(-t * 9)


def snare():
    t = np.arange(int(0.25 * SR)) / SR
    return 0.6 * RNG.uniform(-1, 1, len(t)) * np.exp(-t * 18) + 0.4 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25)


def hat():
    t = np.arange(int(0.05 * SR)) / SR
    return np.diff(np.concatenate([[0], RNG.uniform(-1, 1, len(t))])) * np.exp(-t * 90) * 0.5


def bass_note(m, dur):
    t = np.arange(int(dur * SR)) / SR
    f = hz(m)
    x = 0.7 * np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) + 0.12 * np.sin(6 * np.pi * f * t)
    env = np.exp(-t * 3) * np.minimum(1, t * 300)
    env[-int(0.02 * SR):] *= np.linspace(1, 0, int(0.02 * SR))
    return x * env


def organ(ms, dur):
    t = np.arange(int(dur * SR)) / SR
    x = sum(np.sin(2 * np.pi * hz(m) * t) + 0.5 * np.sin(4 * np.pi * hz(m) * t) + 0.25 * np.sin(6 * np.pi * hz(m) * t) for m in ms)
    return x * np.minimum(1, t / 0.05) * np.minimum(1, (dur - t) / 0.05) / max(len(ms), 1)


def brass(ms, dur):
    """Band-limited sawtooth with a filter-sweep-like brightness envelope: a horn stab."""
    t = np.arange(int(dur * SR)) / SR
    x = np.zeros_like(t)
    bright = np.exp(-t * 6)
    for m in ms:
        f = hz(m) * (1 + 0.003 * np.sin(2 * np.pi * 5.5 * t))  # vibrato
        ph = 2 * np.pi * np.cumsum(f) / SR
        for k in range(1, 16):
            if k * hz(m) > 8000:
                break
            x += (np.sin(k * ph) / k) * (0.35 + 0.65 * bright ** (k / 4))
    env = np.minimum(1, t / 0.03) * np.minimum(1, (dur - t) / 0.04)
    return x * env / max(len(ms), 1)


def build_mix(take: dict, guitar: np.ndarray, start: float) -> dict[str, np.ndarray]:
    n = len(guitar)
    drums, bass, keys, horns = (np.zeros(n) for _ in range(4))
    beats = [(t - start, pos, meas) for t, pos, meas in take["beats"] if start <= t < start + SECONDS]
    period = float(np.median(np.diff([b[0] for b in beats]))) if len(beats) > 2 else 0.5

    def chord_at(t):
        for c0, d, lab in take["chords"]:
            if c0 <= t + start < c0 + d:
                return chord_pcs(lab)
        return -1, []

    for t, pos, _ in beats:
        place(drums, kick() * 0.8 if pos in (1, 3) else snare() * 0.5, t)
        place(drums, hat() * 0.4, t)
        place(drums, hat() * 0.3, t + period / 2)
        root, pcs = chord_at(t)
        if root >= 0:
            place(bass, bass_note(36 + root if root < 4 else 24 + root, period * 0.9) * 0.6, t)
            if pos == 1:
                ms = [60 + p if p < 7 else 48 + p for p in pcs[:4]]
                place(keys, organ(ms, period * 4 * 0.95) * 0.13, t)
            if pos in (2, 4):  # horn stab on the "and" after beats 2 and 4
                ms = [67 + ((p - 7) % 12) for p in pcs[:3]]
                place(horns, brass(ms, period * 0.4) * 0.22, t + period / 2)
    g = guitar / (np.abs(guitar).max() + 1e-9) * 0.5
    return {"guitar": g, "drums": drums, "bass": bass, "keys": keys, "horns": horns}


def infer_harmony(ann: dict, tempo: float, length: float) -> dict:
    """For data without chord/beat labels (EGSet12): a beat grid from the tempo and one
    chord per bar guessed from the guitar's own notes (low notes weigh more)."""
    period = 60.0 / tempo
    beats = [(k * period, k % 4 + 1, k // 4 + 1) for k in range(int(length / period) + 1)]
    chords = []
    for b in range(int(length / (4 * period)) + 1):
        t0, t1 = b * 4 * period, (b + 1) * 4 * period
        w = np.zeros(12)
        for n in ann["notes"]:
            if t0 <= n["start"] < t1:
                w[n["pitch"] % 12] += (n["end"] - n["start"]) * (2.0 if n["pitch"] < 52 else 1.0)
        if w.sum() == 0:
            continue
        root = int(np.argmax(w))
        minor = w[(root + 3) % 12] > w[(root + 4) % 12]
        name = [k for k, v in PC.items() if v == root and len(k) <= 2 and "b" not in k][0]
        chords.append((t0, 4 * period, f"{name}:{'min' if minor else 'maj'}"))
    return {**ann, "beats": beats, "chords": chords}


# ----------------------------------------------------------------------------- commands

def cmd_build(gs: Path, bench: Path) -> None:
    import soundfile as sf

    bench.mkdir(parents=True, exist_ok=True)
    for name in TAKES:
        ann = load_jams(gs / "ann" / f"{name}.jams")
        audio, sr = sf.read(str(gs / "mic" / f"{name}_mic.wav"))
        if sr != SR:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
        start = max(0.0, ann["notes"][0]["start"] - 0.5)
        guitar = audio[int(start * SR): int((start + SECONDS) * SR)]
        parts = build_mix(ann, guitar, start)
        mix = sum(parts.values())
        peak = np.abs(mix).max() * 1.05
        d = bench / name
        d.mkdir(exist_ok=True)
        sf.write(str(d / "guitar.wav"), parts["guitar"] / peak, SR)
        sf.write(str(d / "mix.wav"), mix / peak, SR)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(d / "mix.wav"), "-b:a", "192k",
                        str(d / "mix.mp3")], check=True)
        clip = lambda xs: [x for x in xs if 0 <= x["start"] - start < SECONDS]
        truth = {
            "notes": [{**x, "start": x["start"] - start, "end": x["end"] - start} for x in clip(ann["notes"])],
            "chords": [(t - start, du, lab) for t, du, lab in ann["chords"] if t - start < SECONDS and t + du > start],
            "beats": [(t - start, p, m) for t, p, m in ann["beats"] if 0 <= t - start < SECONDS],
        }
        (d / "truth.json").write_text(json.dumps(truth))
        print(f"{name}: {len(truth['notes'])} notes")


def cmd_build_egset(eg: Path, bench: Path) -> None:
    """EGSet12: twelve real electric guitar pieces with official tabs (CC BY 4.0).
    Writes <bench>/solo/<piece> (the recording itself) and <bench>/band/<piece> (with backing)."""
    import soundfile as sf
    import librosa

    for name in sorted(p.stem for p in eg.glob("*.jams")):
        j = json.loads((eg / f"{name}.jams").read_text())
        ann = load_jams(eg / f"{name}.jams")
        tempo = next((a["data"][0]["value"] for a in j["annotations"] if a["namespace"] == "tempo"), 120)
        audio, sr = sf.read(str(eg / f"{name}.wav"))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SR:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
        length = len(audio) / SR
        ann = infer_harmony(ann, float(tempo), length)
        global SECONDS
        SECONDS = length
        parts = build_mix(ann, audio, 0.0)
        truth = {"notes": ann["notes"], "chords": ann["chords"], "beats": ann["beats"], "tempo": tempo}
        for kind, sig in (("solo", parts["guitar"]), ("band", sum(parts.values()))):
            d = bench / kind / f"eg{name}"
            d.mkdir(parents=True, exist_ok=True)
            peak = np.abs(sig).max() * 1.05
            sf.write(str(d / "guitar.wav"), parts["guitar"] / peak, SR)
            sf.write(str(d / "mix.wav"), sig / peak, SR)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(d / "mix.wav"), "-b:a", "192k",
                            str(d / "mix.mp3")], check=True)
            (d / "truth.json").write_text(json.dumps(truth))
        bad = sum(1 for n in ann["notes"] if not 0 <= n["fret"] <= 24)
        print(f"eg{name}: {len(ann['notes'])} notes, {tempo} BPM, {length:.0f}s, off-tuning frets: {bad}")


def cmd_run(bench: Path, out: Path, extra: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for d in sorted(p for p in bench.iterdir() if p.is_dir()):
        dst = out / d.name
        subprocess.run([sys.executable, "-m", "musy", str(d / "mix.mp3"), "-o", str(dst), "-q", *extra],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("done", d.name, flush=True)


def sdr(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)  # scale-invariant SDR
    target = a * ref
    return float(10 * np.log10(np.sum(target ** 2) / (np.sum((est - target) ** 2) + 1e-12)))


def score_take(d: Path, res: Path) -> dict:
    import librosa
    import mir_eval

    truth = json.loads((d / "truth.json").read_text())
    pred = json.loads(next(res.glob("*/notes.json")).read_text())
    out: dict = {}

    stem = next(res.glob("*/stems/guitar*.wav"), None)
    if stem is not None:
        ref, _ = librosa.load(str(d / "guitar.wav"), sr=22050)
        est, _ = librosa.load(str(stem), sr=22050)
        out["sdr"] = sdr(ref, est)

    def arr(ns):
        iv = np.array([[n["start"], max(n["end"], n["start"] + 0.02)] for n in ns]).reshape(-1, 2)
        return iv, hz([n["pitch"] for n in ns]) if ns else np.zeros(0)

    ri, rp = arr(truth["notes"])
    ei, ep = arr(pred["notes"])
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, onset_tolerance=0.05, offset_ratio=None)
    out.update(note_p=p, note_r=r, note_f1=f)

    # tab F1: onset + pitch + string must match (uses the fingering of the rendered events)
    events = pred.get("events", [])
    grid_t = pred.get("event_times")
    if grid_t:
        tab_notes = []
        for ev, t in zip(events, grid_t):
            for s, fr in ev["frets"].items():
                tab_notes.append((t, int(s), int(fr)))
        used = set()
        hits = 0
        for n in truth["notes"]:
            for k, (t, s, fr) in enumerate(tab_notes):
                if k not in used and abs(t - n["start"]) < 0.08 and s == n["string"] and fr == n["fret"]:
                    used.add(k)
                    hits += 1
                    break
        tp, tr = hits / max(len(tab_notes), 1), hits / max(len(truth["notes"]), 1)
        out["tab_f1"] = 2 * tp * tr / max(tp + tr, 1e-9)

    if pred.get("chords") and truth["chords"]:
        out["chord_acc"] = chord_accuracy(truth["chords"], pred["chords"])
    if pred.get("downbeats") and truth["beats"]:
        ref_db = np.array([t for t, pos, _ in truth["beats"] if pos == 1])
        est_db = np.array(pred["downbeats"])
        out["downbeat_f"] = float(mir_eval.beat.f_measure(ref_db, est_db, f_measure_threshold=0.07))
    return out


def chord_accuracy(ref, est) -> float:
    """Fraction of time (sampled every 50 ms) where the predicted root and major/minor agree."""
    def at(cs, t, key):
        for c in cs:
            t0, du, lab = key(c)
            if t0 <= t < t0 + du:
                return lab
        return "N"

    def simplify(lab):
        if lab in ("N", "X", None):
            return "N"
        if ":" in lab:  # GuitarSet style "A:min7"
            root, _, q = lab.partition(":")
            minor = q.startswith(("min", "hdim", "dim"))
        else:  # musy style "Am7", "Bb7", "F#"
            root = lab[:2] if len(lab) > 1 and lab[1] in "#b" else lab[:1]
            q = lab[len(root):]
            minor = q.startswith("m") and not q.startswith("maj")
        return f"{PC[root.strip()]}{'m' if minor else ''}"

    hits = tot = 0
    for t in np.arange(0, SECONDS, 0.05):
        r = at(ref, t, lambda c: c)
        if r == "N":
            continue
        e = at(est, t, lambda c: (c["start"], c["end"] - c["start"], c["label"]))
        tot += 1
        hits += simplify(r) == simplify(e)
    return hits / max(tot, 1)


def cmd_score(bench: Path, out: Path) -> None:
    rows = []
    for d in sorted(p for p in bench.iterdir() if p.is_dir()):
        res = out / d.name
        if not res.exists():
            continue
        s = score_take(d, res)
        rows.append(s)
        print(d.name.ljust(22), "  ".join(f"{k}={v:.2f}" for k, v in s.items()))
    keys = sorted({k for r in rows for k in r})
    print("MEAN".ljust(22), "  ".join(f"{k}={np.mean([r[k] for r in rows if k in r]):.2f}" for k in keys))


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    if cmd == "build":
        cmd_build(Path(rest[0]), Path(rest[1]))
    elif cmd == "build-egset":
        cmd_build_egset(Path(rest[0]), Path(rest[1]))
    elif cmd == "run":
        cmd_run(Path(rest[0]), Path(rest[1]), rest[2:])
    elif cmd == "score":
        cmd_score(Path(rest[0]), Path(rest[1]))
    else:
        raise SystemExit(__doc__)
