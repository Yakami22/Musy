"""Evaluate technique detection on IDMT-SMT-Guitar dataset 2 (hand-labelled bends,
vibrato, slides and dead notes in real guitar recordings).

IDMT-SMT-Guitar: https://zenodo.org/records/7544110 (CC BY-NC-ND 4.0, used here only to
measure accuracy; nothing from it is shipped with musy).

    python scripts/techniques_eval.py transcribe <IDMT-SMT-GUITAR_V2 dir> <cache dir>
    python scripts/techniques_eval.py score      <IDMT-SMT-GUITAR_V2 dir> <cache dir>
"""

from __future__ import annotations

import glob
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LABELS = {"BE": "bend", "VI": "vibrato", "SL": "slide", "DN": "dead"}


def load(xml: Path) -> tuple[Path, list[dict]]:
    from defusedxml import ElementTree as ET
    root = ET.parse(str(xml)).getroot()
    audio = xml.parent.parent / "audio"
    stored = root.findtext("globalParameter/audioFileName").replace("\\", "/").split("/")[-1]
    # names don't always agree (typos, suffixes): same stem, then the stored name, then the
    # audio file whose name is the longest prefix of the annotation's
    cands = [audio / (xml.stem + ".wav"), audio / stored]
    prefix = sorted((w for w in audio.glob("*.wav") if xml.stem.startswith(w.stem)),
                    key=lambda w: -len(w.stem))
    wav = next((c for c in cands + prefix if c.exists()), cands[0])
    evs = [{"pitch": int(e.findtext("pitch")), "onset": float(e.findtext("onsetSec")),
            "offset": float(e.findtext("offsetSec")), "style": e.findtext("expressionStyle"),
            "excitation": e.findtext("excitationStyle")} for e in root.iter("event")]
    return wav, evs


def files(base: Path) -> list[Path]:
    return sorted(Path(p) for p in glob.glob(str(base / "dataset2" / "annotation" / "*.xml")))


def cmd_transcribe(base: Path, cache: Path) -> None:
    from musy.transcribe import transcribe
    cache.mkdir(parents=True, exist_ok=True)
    for i, xml in enumerate(files(base)):
        out = cache / (xml.stem + ".json")
        if out.exists():
            continue
        wav, _ = load(xml)
        notes = transcribe(wav, 38, 88)
        out.write_text(json.dumps([[n.start, n.end, n.pitch, n.velocity] for n in notes]))
        if i % 25 == 0:
            print(i, xml.stem, len(notes), flush=True)


def cmd_score(base: Path, cache: Path) -> dict:
    from musy import techniques
    from musy.transcribe import Note

    found, total = Counter(), Counter()     # recall per technique
    false_alarm, normal = Counter(), 0      # technique flags on NO-labelled notes
    for xml in files(base):
        wav, truth = load(xml)
        cached = cache / (xml.stem + ".json")
        if not cached.exists():
            continue
        notes = [Note(s, e, p, v) for s, e, p, v in json.loads(cached.read_text())]
        pred = techniques.detect(wav, notes)
        for ev in truth:
            near = [n for n in pred if abs(n.start - ev["onset"]) < 0.08]
            label = LABELS.get(ev["style"])
            flags = {
                "bend": any(n.bend for n in near),
                "vibrato": any(n.vibrato for n in near),
                "slide": any(n.slide_in or n.legato == "slide" for n in near),
                "dead": any(n.dead for n in near) or (bool(near) is False and ev["style"] == "DN"
                                                       and False),
                "legato": any(n.legato in ("hammer", "pull") for n in near),
            }
            if label:
                total[label] += 1
                found[label] += flags[label]
            elif ev["style"] == "NO":
                normal += 1
                for k, v in flags.items():
                    false_alarm[k] += v
    print("technique   recall")
    for k in ("bend", "vibrato", "slide", "dead"):
        print(f"  {k:8s}  {found[k]:4d}/{total[k]:<4d} = {found[k] / max(total[k], 1):.2f}")
    print(f"false alarms on {normal} normal notes:",
          "  ".join(f"{k} {false_alarm[k] / max(normal, 1):.3f}" for k in ("bend", "vibrato", "slide", "dead", "legato")))
    return {"recall": {k: found[k] / max(total[k], 1) for k in total},
            "false_alarm": {k: false_alarm[k] / max(normal, 1) for k in false_alarm}}


if __name__ == "__main__":
    cmd, base, cache = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    {"transcribe": cmd_transcribe, "score": cmd_score}[cmd](base, cache)
