"""Build the demo songs shipped in examples/demos/.

Each demo is a short excerpt of a real guitar recording from a CC BY 4.0 dataset, with
a backing band (drums, bass, organ, horn stabs) synthesized by scripts/benchmark.py
following the recording's own beats and chords.

    python scripts/make_demos.py <guitarset_dir> <egset12_dir>

Credits:
  GuitarSet: Q. Xi, R. M. Bittner, J. Pauwels, X. Ye, J. P. Bello (ISMIR 2018), CC BY 4.0
  EGSet12: H. Pedroza, W. Abreu, R. Corey, I. Roman (2024), CC BY 4.0
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "examples" / "demos"
GUITARSET = "GuitarSet (Xi, Bittner, Pauwels, Ye & Bello, ISMIR 2018), CC BY 4.0"
EGSET = "EGSet12 (Pedroza, Abreu, Corey & Roman, 2024), CC BY 4.0"

DEMOS = [
    {"id": "funk-rhythm", "source": "00_Funk1-114-Ab_comp", "title": "Funk rhythm",
     "style": "Funk", "seconds": 20,
     "about": "Tight 16th-note chord stabs over a funk groove: listen for how short and percussive the chords are."},
    {"id": "rock-riff", "source": "00_Rock2-142-D_comp", "title": "Rock riff",
     "style": "Rock", "seconds": 20,
     "about": "A driving rock part built on power chords and a repeating riff."},
    {"id": "rock-lead", "source": "00_Rock1-130-A_solo", "title": "Rock lead",
     "style": "Rock", "seconds": 22,
     "about": "Single-note lead lines in A: great for spotting the scale and the techniques."},
    {"id": "bossa-nova", "source": "00_BN1-129-Eb_comp", "title": "Bossa nova",
     "style": "Bossa nova", "seconds": 20,
     "about": "Jazzy chord voicings in a gentle Brazilian rhythm: lots of 7th chords."},
    {"id": "jazz-solo", "source": "00_Jazz1-130-D_solo", "title": "Jazz solo",
     "style": "Jazz", "seconds": 22,
     "about": "A melodic jazz line over changing chords: notice the notes outside the scale."},
    {"id": "acoustic-strum", "source": "00_SS1-68-E_comp", "title": "Acoustic strumming",
     "style": "Singer-songwriter", "seconds": 22,
     "about": "Open-chord strumming in E, the way most people start playing guitar."},
    {"id": "electric-piece", "source": "egset:07", "title": "Electric guitar piece",
     "style": "Electric", "seconds": 22,
     "about": "A real Telecaster through an amp, played by a professional guitarist."},
]


def build(gs: Path, eg: Path) -> None:
    import librosa
    import soundfile as sf

    OUT.mkdir(parents=True, exist_ok=True)
    meta = []
    for d in DEMOS:
        src = d["source"]
        if src.startswith("egset:"):
            num = src.split(":")[1]
            ann = B.load_jams(eg / f"{num}.jams")
            j = json.loads((eg / f"{num}.jams").read_text())
            tempo = next((a["data"][0]["value"] for a in j["annotations"] if a["namespace"] == "tempo"), 120)
            audio, sr = sf.read(str(eg / f"{num}.wav"))
            credit = EGSET
        else:
            ann = B.load_jams(gs / "ann" / f"{src}.jams")
            audio, sr = sf.read(str(gs / "mic" / f"{src}_mic.wav"))
            tempo = float(src.split("-")[1])
            credit = GUITARSET
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != B.SR:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=B.SR)
        if not ann["beats"]:
            ann = B.infer_harmony(ann, float(tempo), len(audio) / B.SR)
        start = max(0.0, ann["notes"][0]["start"] - 0.4)
        B.SECONDS = d["seconds"]
        guitar = audio[int(start * B.SR): int((start + d["seconds"]) * B.SR)]
        parts = B.build_mix(ann, guitar, start)
        mix = sum(parts.values())
        n = len(mix)
        fade = np.ones(n)
        k = int(0.6 * B.SR)
        fade[-k:] = np.linspace(1, 0, k)  # gentle fade-out at the end of the excerpt
        mix = mix * fade / (np.abs(mix).max() * 1.05)
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "demo.wav"
            sf.write(str(wav), mix, B.SR)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-b:a", "160k",
                            "-metadata", f"title={d['title']} (Musy demo)",
                            "-metadata", f"comment=Guitar: {credit}. Backing band synthesized by Musy.",
                            str(OUT / f"{d['id']}.mp3")], check=True)
        meta.append({"id": d["id"], "title": d["title"], "style": d["style"], "about": d["about"],
                     "tempo": round(float(tempo)), "seconds": d["seconds"], "file": f"{d['id']}.mp3",
                     "credit": f"Guitar: {credit}. Backing band added by Musy."})
        print(d["id"], "ok")
    (OUT / "demos.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
