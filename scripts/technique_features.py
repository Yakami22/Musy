"""Dump per-note technique features on IDMT-SMT-Guitar dataset 2 for threshold tuning.

    python scripts/technique_features.py <IDMT-SMT-GUITAR_V2 dir> <cache dir> <out.json>
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import techniques_eval as E  # noqa: E402
from musy import techniques as tq  # noqa: E402
from musy.transcribe import Note  # noqa: E402


def features(a, n: Note, nxt: Note | None) -> dict:
    c = tq.pitch_contour(a, n)
    good = ~np.isnan(c)
    f = {"dur": n.end - n.start, "attack": tq.attack_strength(a, n.start),
         "bright": tq.pick_brightness(a, n.start)}
    if good.sum() >= 4:
        x = tq._smooth(c, 3)
        head = float(np.median(x[: max(2, int(0.04 * tq.FPS))]))
        f["rise"] = float(np.max(x) - head)
        f["max_jump"] = float(np.nanmax(np.abs(np.diff(c[good])))) if good.sum() > 2 else 0.0
        f["head"] = head
        trend = tq._smooth(c, int(0.3 * tq.FPS))
        d = (x - trend)[int(0.06 * tq.FPS):]
        if len(d) > 5:
            f["vib_depth"] = float(np.percentile(d, 95) - np.percentile(d, 5))
            cr = np.flatnonzero(np.diff(np.sign(d)) != 0)
            f["vib_cycles"] = len(cr) / 2
            if len(cr) >= 3:
                half = np.diff(cr) / tq.FPS
                f["vib_rate"] = float(1 / (2 * np.median(half)))
                f["vib_reg"] = float(np.std(half) / np.mean(half))
    if nxt is not None:
        f["next_step"] = nxt.pitch - n.pitch
        f["next_gap"] = nxt.start - n.end
        f["next_bright"] = tq.pick_brightness(a, nxt.start)
        f["next_attack"] = tq.attack_strength(a, nxt.start)
    return f


def main(base: Path, cache: Path, out: Path) -> None:
    rows = []
    for xml in E.files(base):
        c = cache / (xml.stem + ".json")
        if not c.exists():
            continue
        wav, truth = E.load(xml)
        notes = sorted((Note(*x) for x in json.loads(c.read_text())), key=lambda n: n.start)
        a = tq.analyse_audio(wav)
        typ_att = np.percentile([tq.attack_strength(a, n.start) for n in notes] or [1], 70) or 1
        typ_br = np.percentile([tq.pick_brightness(a, n.start) for n in notes] or [0], 70)
        for ev in truth:
            near = [i for i, n in enumerate(notes) if abs(n.start - ev["onset"]) < 0.08]
            if not near:
                rows.append({"file": xml.stem, "label": ev["style"], "matched": False})
                continue
            i = near[0]
            f = features(a, notes[i], notes[i + 1] if i + 1 < len(notes) else None)
            f["attack"] /= typ_att
            f["bright"] -= typ_br
            if "next_bright" in f:
                f["next_bright"] -= typ_br
                f["next_attack"] /= typ_att
            rows.append({"file": xml.stem, "label": ev["style"], "matched": True, **f})
    out.write_text(json.dumps(rows))
    print(len(rows), "notes")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
