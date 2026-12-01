"""Compare musy's notes.json against a ground-truth note list (mir_eval note metrics)."""

from __future__ import annotations

import argparse
import json

import numpy as np


def _arrays(notes):
    iv = np.array([[n["start"], max(n["end"], n["start"] + 0.01)] for n in notes]).reshape(-1, 2)
    hz = np.array([440.0 * 2 ** ((n["pitch"] - 69) / 12) for n in notes])
    return iv, hz


def main():
    import mir_eval

    ap = argparse.ArgumentParser()
    ap.add_argument("truth")
    ap.add_argument("pred")
    ap.add_argument("--onset-tol", type=float, default=0.05)
    args = ap.parse_args()
    truth = json.load(open(args.truth))["notes"]
    pred = json.load(open(args.pred))["notes"]
    ri, rp = _arrays(truth)
    ei, ep = _arrays(pred)
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ri, rp, ei, ep, onset_tolerance=args.onset_tol, offset_ratio=None)
    # pitch-class only (forgives octave errors)
    pc = lambda hz: 440.0 * 2 ** (((np.round(12 * np.log2(hz / 440.0)) % 12)) / 12)
    p2, r2, f2, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ri, pc(rp), ei, pc(ep), onset_tolerance=args.onset_tol, offset_ratio=None)
    print(f"reference notes: {len(truth)}   predicted notes: {len(pred)}")
    print(f"onset+pitch       P={p:.2f} R={r:.2f} F1={f:.2f}  (onset tol {args.onset_tol * 1000:.0f} ms)")
    print(f"onset+pitch class P={p2:.2f} R={r2:.2f} F1={f2:.2f}  (octave errors forgiven)")


if __name__ == "__main__":
    main()
