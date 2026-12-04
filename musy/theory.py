"""Music analysis for players: key, song sections, and a plain-English explanation of
how the song works (scale, chord progression and what each chord does, rhythm feel,
riff repetition, where it sits on the neck, and what to improvise with).

Everything is computed from the song itself with simple, explainable rules.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import re
import numpy as np

SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
PC = {n: i for i, n in enumerate(SHARP)} | {n: i for i, n in enumerate(FLAT)}
# Krumhansl-Kessler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
CHORD_TONES = {"": [0, 4, 7], "m": [0, 3, 7], "7": [0, 4, 7, 10], "m7": [0, 3, 7, 10]}
SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}
PENTATONIC = {"major": [0, 2, 4, 7, 9], "minor": [0, 3, 5, 7, 10]}
STANDARD = [40, 45, 50, 55, 59, 64]


def parse_chord(label: str) -> tuple[int, str] | None:
    """'Bbm7' -> (10, 'm7'); 'N' -> None."""
    if not label or label == "N":
        return None
    root = label[:2] if len(label) > 1 and label[1] in "#b" else label[:1]
    if root not in PC:
        return None
    q = label[len(root):]
    return PC[root], q if q in CHORD_TONES else ""


def spell(pc: int, tonic: int, mode: str) -> str:
    """Note name with the spelling a musician would use in this key (flats or sharps)."""
    flat_keys_major = {5, 10, 3, 8, 1, 6}          # F Bb Eb Ab Db Gb
    flat_keys_minor = {2, 7, 0, 5, 10, 3}           # Dm Gm Cm Fm Bbm Ebm
    use_flat = tonic in (flat_keys_minor if mode == "minor" else flat_keys_major)
    return (FLAT if use_flat else SHARP)[pc % 12]


def respell(label: str, tonic: int, mode: str) -> str:
    """'C#' -> 'Db' in Ab major: chord roots named the way the key spells them."""
    c = parse_chord(label)
    if c is None:
        return label
    root = label[:2] if len(label) > 1 and label[1] in "#b" else label[:1]
    return spell(c[0], tonic, mode) + label[len(root):]


def respell_result(result: dict, key: dict) -> None:
    """Rename chord labels in a result (chord list and alphaTex) to the key's spelling."""
    if not key:
        return
    t, m = key["tonic"], key["mode"]
    for c in result.get("chords", []):
        c["label"] = respell(c["label"], t, m)
    if result.get("alphatex"):
        result["alphatex"] = re.sub(r'ch "([^"]+)"', lambda mt: f'ch "{respell(mt.group(1), t, m)}"',
                                    result["alphatex"])


# --------------------------------------------------------------------------- key

def pitch_class_profile(chords: list[dict], notes: list[dict]) -> np.ndarray:
    h = np.zeros(12)
    for c in chords:
        p = parse_chord(c["label"])
        if p is None:
            continue
        root, q = p
        dur = max(0.0, c["end"] - c["start"])
        for k, iv in enumerate(CHORD_TONES[q]):
            h[(root + iv) % 12] += dur * (1.5 if k == 0 else 1.0)
    for n in notes:
        if n.get("dead") or n.get("pitch", -1) < 0:
            continue
        h[n["pitch"] % 12] += 0.5 * max(0.05, n["end"] - n["start"])
    return h


def detect_key(chords: list[dict], notes: list[dict]) -> dict:
    h = pitch_class_profile(chords, notes)
    if h.sum() == 0:
        return {}
    scores = []
    for mode, prof in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
        for t in range(12):
            scores.append((float(np.corrcoef(h, np.roll(prof, t))[0, 1]), t, mode))
    scores.sort(reverse=True)
    r, tonic, mode = scores[0]
    second = scores[1][0]
    return {"tonic": tonic, "mode": mode, "name": f"{spell(tonic, tonic, mode)} {mode}",
            "confidence": round(r, 3), "margin": round(r - second, 3)}


# --------------------------------------------------------------------------- sections

def sections(mix: Path, beats: list[float], downbeat_phase: int, beats_per_bar: int,
             duration: float) -> list[dict]:
    """Song sections from bar-level self-similarity: segments that sound alike get the
    same letter (A, B, C...). Boundaries fall on bar lines."""
    import librosa

    beats = np.asarray(beats, dtype=float)
    bar_starts = beats[downbeat_phase::beats_per_bar]
    if len(bar_starts) < 6:
        return [{"start": 0.0, "end": float(duration), "label": "A", "name": "Whole song"}]
    y, sr = librosa.load(str(mix), sr=22050, mono=True)
    hop = 512
    frames = librosa.time_to_frames(bar_starts, sr=sr, hop_length=hop)
    harm = librosa.effects.harmonic(y, margin=2.0)
    chroma = librosa.feature.chroma_cqt(y=harm, sr=sr, hop_length=hop)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=hop, n_mfcc=13)
    rms = librosa.feature.rms(y=y, hop_length=hop)
    feats = []
    for f, w in ((chroma, 1.0), (mfcc[1:], 0.6), (rms, 0.4)):
        s = librosa.util.sync(f, frames, aggregate=np.mean)
        s = (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-9)
        feats.append(w * s)
    X = np.vstack(feats)  # (features, bars + 1)
    n_bars = X.shape[1]
    k = int(np.clip(round(duration / 25), 2, 8))
    k = min(k, max(2, n_bars // 4))
    bounds = librosa.segment.agglomerative(X, k)
    bounds = sorted(set(int(b) for b in bounds) | {0})
    segs = [(bounds[i], bounds[i + 1] if i + 1 < len(bounds) else n_bars) for i in range(len(bounds))]
    segs = [(a, b) for a, b in segs if b > a]
    # merge segments shorter than 2 bars into the previous one
    merged: list[list[int]] = []
    for a, b in segs:
        if merged and b - a < 2:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    # label by similarity of the segments' average sound
    means = [X[:, a:b].mean(axis=1) for a, b in merged]
    labels: list[str] = []
    reps: list[tuple[str, np.ndarray]] = []
    for m in means:
        best, sim = None, -1.0
        for lab, r in reps:
            s = float(np.dot(m, r) / (np.linalg.norm(m) * np.linalg.norm(r) + 1e-9))
            if s > sim:
                best, sim = lab, s
        if best is not None and sim >= 0.75:
            labels.append(best)
        else:
            lab = chr(ord("A") + len(reps))
            reps.append((lab, m))
            labels.append(lab)
    bar_t = list(bar_starts) + [duration]

    def t(i: int) -> float:
        return float(bar_t[min(i, len(bar_t) - 1)])

    out = []
    for (a, b), lab in zip(merged, labels):
        if out and out[-1]["label"] == lab:
            out[-1]["end"] = t(b)
            continue
        out.append({"start": 0.0 if a == 0 else t(a), "end": t(b), "label": lab})
    out[-1]["end"] = float(duration)
    counts = Counter(s["label"] for s in out)
    for i, s in enumerate(out):
        bars = max(1, round((s["end"] - s["start"]) / (np.median(np.diff(beats)) * beats_per_bar)))
        s["bars"] = int(bars)
        if i == 0 and counts[s["label"]] == 1 and len(out) > 2:
            s["name"] = "Intro"
        elif i == len(out) - 1 and counts[s["label"]] == 1 and len(out) > 2:
            s["name"] = "Outro"
        else:
            s["name"] = f"Part {s['label']}"
    return out


# --------------------------------------------------------------------------- explanation

ROMAN = {0: "I", 1: "bII", 2: "II", 3: "bIII", 4: "III", 5: "IV", 6: "#IV", 7: "V", 8: "bVI",
         9: "VI", 10: "bVII", 11: "VII"}


def roman(label: str, tonic: int) -> str:
    p = parse_chord(label)
    if p is None:
        return "–"
    root, q = p
    num = ROMAN[(root - tonic) % 12]
    if q.startswith("m"):
        acc = num[:1] if num[0] in "b#" else ""
        num = acc + num[len(acc):].lower()
    return num + ("7" if q.endswith("7") else "")


FUNCTION = {  # (mode, degree, minor-quality?) -> what the chord does, in plain words
    ("major", 0, False): "the home chord (tonic): everything feels settled here",
    ("major", 2, True): "a 'pre-dominant' chord: it starts the journey away from home",
    ("major", 4, True): "a soft, slightly sad colour close to home",
    ("major", 5, False): "the IV chord: it moves away from home and opens the sound up",
    ("major", 7, False): "the V (dominant) chord: it creates tension that wants to resolve home",
    ("major", 9, True): "the relative minor: the same notes as the home key, with a sadder mood",
    ("major", 10, False): "a chord borrowed from the minor key: very common in rock",
    ("minor", 0, True): "the home chord (tonic) of the minor key",
    ("minor", 0, False): "a major/dominant chord on the home note: the bluesy mix of major and minor that funk and blues love",
    ("major", 0, True): "a minor chord on the home note: a darker, bluesy twist on home",
    ("minor", 10, True): "the bvii: a mellow step below home",
    ("major", 2, False): "a major II: a bright, slightly surprising lift (very common in pop and Beatles songs)",
    ("minor", 5, True): "the iv chord: it darkens the mood before coming home",
    ("minor", 5, False): "a major IV in a minor key: the 'Dorian' sound, bright and funky (soul, funk, Santana)",
    ("minor", 7, False): "a major V: strong tension that pulls back to the minor home chord",
    ("minor", 7, True): "a minor v: a gentle move away and back",
    ("minor", 3, False): "the relative major: a brighter moment using the same notes",
    ("minor", 8, False): "the bVI: an epic, dramatic colour",
    ("minor", 10, False): "the bVII: a strong rock/folk move that leads back home",
}

FAMOUS = [  # (name, roman loop, explanation)
    ("the 'pop' progression", ["I", "V", "vi", "IV"], "used in hundreds of hits: home, tension, sad, open, repeat"),
    ("the 'pop' progression", ["vi", "IV", "I", "V"], "the minor-start version of the most famous pop loop"),
    ("ii–V–I", ["ii", "V", "I"], "the backbone of jazz: build up, tension, resolve"),
    ("ii–V–I", ["ii7", "V7", "I"], "the backbone of jazz: build up, tension, resolve"),
    ("I–IV–V", ["I", "IV", "V"], "the three-chord trick behind rock'n'roll, blues and folk"),
    ("the Andalusian cadence", ["i", "bVII", "bVI", "V"], "a descending flamenco/rock line that feels dramatic"),
    ("a minor rock loop", ["i", "bVII", "bVI"], "descending minor chords, a classic rock sound"),
    ("the Dorian vamp", ["i7", "IV7"], "two chords rocking back and forth: the heart of funk and soul grooves"),
    ("the Dorian vamp", ["i", "IV"], "two chords rocking back and forth: the heart of funk and soul grooves"),
]


def chord_loop(labels: list[str]) -> list[str]:
    """The repeating chord cycle (most coverage), from a list of chord labels in time order."""
    seq = [l for l in labels if l != "N"]
    seq = [l for i, l in enumerate(seq) if i == 0 or l != seq[i - 1]]
    if len(seq) < 2:
        return seq
    best, best_cov = seq[: min(4, len(seq))], 0
    for L in range(1, min(8, len(seq) // 2) + 1):
        reps = Counter(tuple(seq[i:i + L]) for i in range(len(seq) - L + 1)
                       if tuple(seq[i:i + L]) == tuple(seq[i + L:i + 2 * L]))
        if reps:
            loop, n = reps.most_common(1)[0]
            cov = (n + 1) * L
            if cov > best_cov * 1.15:  # prefer shorter loops unless a longer one explains much more
                best, best_cov = list(loop), cov
    return _min_period(best)


def _min_period(loop: list[str]) -> list[str]:
    """['Cm7','F7','Cm7','F7'] -> ['Cm7','F7']"""
    n = len(loop)
    for p in range(1, n):
        if n % p == 0 and loop == loop[:p] * (n // p):
            return loop[:p]
    return loop


def _rotations(x: list[str]) -> list[list[str]]:
    return [x[i:] + x[:i] for i in range(len(x))]


def rhythm(notes: list[dict], beats: list[float], downbeat_phase: int) -> dict:
    beats = np.asarray(beats, dtype=float)
    on = [n for n in notes if not n.get("dead")] + [n for n in notes if n.get("dead")]
    if len(beats) < 4 or not on:
        return {}
    pos = np.interp([n["start"] for n in on], beats, np.arange(len(beats)))
    frac = (pos - np.floor(pos))
    on_beat = np.mean((frac < 0.12) | (frac > 0.88))
    eighth = np.mean(np.abs(frac - 0.5) < 0.12)
    sixteenth = np.mean((np.abs(frac - 0.25) < 0.1) | (np.abs(frac - 0.75) < 0.1))
    span = max(1e-6, on[-1]["start"] - on[0]["start"]) if len(on) > 1 else 1.0
    density = len(on) / span
    if sixteenth > 0.2:
        feel = "a busy 16th-note groove: many notes fall between the beats (typical of funk and R&B)"
    elif eighth > 0.25:
        feel = "an 8th-note groove: notes on the beats and halfway between them"
    elif on_beat > 0.6:
        feel = "mostly on the beat: a steady, easy-to-follow rhythm"
    else:
        feel = "a mixed, syncopated rhythm"
    return {"on_beat": round(float(on_beat), 2), "eighths": round(float(eighth), 2),
            "sixteenths": round(float(sixteenth), 2), "syncopation": round(float(1 - on_beat), 2),
            "notes_per_second": round(float(density), 1), "feel": feel}


def riff_repetition(events: list[dict], beats_per_bar: int, subdivisions: int) -> dict:
    """How often the most common bar (or 2-bar phrase) pattern comes back."""
    per_bar: dict[int, set] = {}
    spb = beats_per_bar * subdivisions
    for e in events:
        b = e["slot"] // spb
        for p in e["pitches"]:
            per_bar.setdefault(b, set()).add((e["slot"] % spb, p))
    bars = [per_bar[b] for b in sorted(per_bar) if len(per_bar[b]) >= 2]
    if len(bars) < 4:
        return {}

    def sim(a, b):
        return len(a & b) / max(1, len(a | b))

    best_n = max(sum(1 for b in bars if sim(a, b) >= 0.5) for a in bars)
    return {"repeats": int(best_n), "bars_with_notes": len(bars), "share": round(best_n / len(bars), 2)}


def neck_position(events: list[dict]) -> dict:
    frets = [f for e in events for f in e["frets"].values() if f > 0]
    strings = Counter(int(s) for e in events for s, f in e["frets"].items() if f >= 0)
    if not frets:
        return {}
    names = ["low E", "A", "D", "G", "B", "high e"]
    top = [names[s] for s, _ in strings.most_common(2)]
    return {"median_fret": int(np.median(frets)), "low": int(np.percentile(frets, 10)),
            "high": int(np.percentile(frets, 90)), "main_strings": top}


def improvisation(key: dict, tuning: list[int]) -> dict:
    """Pentatonic box to solo with, positioned at the key's root on the low E string."""
    if not key:
        return {}
    mode, tonic = key["mode"], key["tonic"]
    scale = [(tonic + iv) % 12 for iv in PENTATONIC[mode]]
    root_fret = (tonic - tuning[0]) % 12
    if mode == "major":  # major pentatonic box: start a fret below the root shape
        root_fret = (root_fret - 3) % 12 if root_fret >= 3 else root_fret + 9
    lo = root_fret
    positions = []
    for s, open_pitch in enumerate(tuning):
        for f in range(max(0, lo - 1), lo + 5):
            pc = (open_pitch + f) % 12
            if pc in scale:
                positions.append({"string": s, "fret": f, "root": pc == tonic})
    name = f"{spell(tonic, tonic, mode)} {mode} pentatonic"
    return {"scale": name, "notes": [spell(p, tonic, mode) for p in scale], "from_fret": max(0, lo - 1),
            "to_fret": lo + 4, "positions": positions,
            "tip": f"Start on the root ({spell(tonic, tonic, mode)}) at fret {root_fret if mode == 'minor' else (tonic - tuning[0]) % 12} "
                   f"of the low E string and use only these notes: they all sound good over this song."}


def explain(result: dict) -> dict:
    """Beginner-friendly explanation of how the song works, from an analysed result."""
    chords = result.get("chords", [])
    notes = result.get("notes", [])
    key = detect_key(chords, notes)
    out: dict = {"key": key}
    if not key:
        return out
    respell_result(result, key)
    chords = result.get("chords", [])
    tonic, mode = key["tonic"], key["mode"]
    scale = [(tonic + iv) % 12 for iv in SCALES[mode]]
    pitched = [n for n in notes if not n.get("dead") and n.get("pitch", -1) >= 0]
    in_scale = np.mean([n["pitch"] % 12 in scale for n in pitched]) if pitched else 0.0
    out["scale"] = {"notes": [spell(p, tonic, mode) for p in scale], "fit": round(float(in_scale), 2)}
    # chords: what's used, how long, and what each does
    usage = Counter()
    for c in chords:
        if c["label"] != "N":
            usage[c["label"]] += c["end"] - c["start"]
    total = sum(usage.values()) or 1
    chord_info = []
    for lab, dur in usage.most_common(8):
        p = parse_chord(lab)
        if p is None:
            continue
        degree = (p[0] - tonic) % 12
        minor = p[1].startswith("m")
        fn = FUNCTION.get((mode, degree, minor))
        chord_info.append({"chord": lab, "roman": roman(lab, tonic), "share": round(dur / total, 2),
                           "role": fn or "a colour chord outside the basic key: it adds surprise"})
    out["chords"] = chord_info
    loop = chord_loop([c["label"] for c in chords])
    loop_roman = [roman(c, tonic) for c in loop]
    out["progression"] = {"chords": loop, "roman": loop_roman}
    for name, pattern, why in FAMOUS:
        if len(pattern) == len(loop_roman) and pattern in _rotations(loop_roman):
            out["progression"].update(name=name, why=why)
            break
    else:
        if len(set(loop)) == 1:
            out["progression"].update(name="a one-chord vamp", why="the band stays on one chord and the groove does the work")
    out["rhythm"] = rhythm(notes, result.get("beats", []), result.get("downbeat_phase", 0))
    out["riff"] = riff_repetition(result.get("events", []), result.get("beats_per_bar", 4),
                                  result.get("subdivisions", 4))
    out["neck"] = neck_position(result.get("events", []))
    out["improvise"] = improvisation(key, STANDARD)
    out["highlights"] = highlights(out, result)
    return out


def highlights(x: dict, result: dict) -> list[dict]:
    """'Why it sounds good' points, each tied to something measured in the song."""
    h = []
    key, sc = x["key"], x.get("scale", {})
    if sc.get("fit", 0) >= 0.8:
        h.append({"title": "Notes that belong together",
                  "text": f"{round(sc['fit'] * 100)}% of the guitar notes come from the {key['name']} scale "
                          f"({' '.join(sc['notes'])}). Staying inside one scale is what makes a part sound 'right'."})
    elif sc:
        h.append({"title": "Spicy outside notes",
                  "text": f"Only {round(sc['fit'] * 100)}% of the guitar notes are in the {key['name']} scale: "
                          "the rest add colour and tension (blue notes, passing notes, chromatic moves)."})
    prog = x.get("progression", {})
    if prog.get("name"):
        h.append({"title": f"The chords: {prog['name']}",
                  "text": f"{' – '.join(prog['chords'])} ({' – '.join(prog['roman'])}): {prog['why']}."})
    elif len(prog.get("chords", [])) >= 2:
        h.append({"title": "A repeating chord cycle",
                  "text": f"The harmony cycles through {' – '.join(prog['chords'])} ({' – '.join(prog['roman'])}). "
                          "Repeating a short cycle gives the ear something to hold on to."})
    if any(c["roman"].upper().startswith("V") and c["roman"] in ("V", "V7") for c in x.get("chords", [])):
        h.append({"title": "Tension and release",
                  "text": "The V chord builds tension that resolves when the music returns to the home chord: "
                          "that pull is what makes chord progressions feel like they're 'going somewhere'."})
    r = x.get("rhythm", {})
    if r:
        h.append({"title": "The groove", "text": f"The guitar plays {r['feel']}. "
                  f"{round(r['syncopation'] * 100)}% of its notes start between the beats."})
    riff = x.get("riff", {})
    if riff and riff.get("share", 0) >= 0.4:
        h.append({"title": "Repetition", "text": f"The same bar pattern comes back {riff['repeats']} times. "
                  "Repeating a riff locks the band together and makes the song easy to remember."})
    t = result.get("technique_counts") or {}
    used = [f"{t[k]} {name}" for k, name in (("muted", "muted strums"), ("bends", "bends"), ("vibrato", "vibrato notes"),
                                             ("slides", "slides"), ("hammer_pull", "hammer-ons/pull-offs")) if t.get(k)]
    if used:
        h.append({"title": "Touch and expression", "text": "Techniques found: " + ", ".join(used) +
                  ". These details are what make a part sound like a real player rather than a list of notes."})
    nk = x.get("neck", {})
    if nk:
        h.append({"title": "Where it's played", "text": f"Mostly around fret {nk['median_fret']} "
                  f"(frets {nk['low']}–{nk['high']}), mainly on the {' and '.join(nk['main_strings'])} strings."})
    return h
