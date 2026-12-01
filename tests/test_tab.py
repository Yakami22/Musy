import numpy as np
import pytest

from musy.tab import (Grid, assign_fingerings, group_events, name_to_midi, parse_tuning,
                      tablature)
from musy.transcribe import Note, drop_quiet_simultaneous

STD = parse_tuning("standard")
BPM = 120
BEATS = np.arange(0, 20, 60 / BPM)  # a steady beat every 0.5 s


def note(beat, pitch, dur=0.4, vel=0.8):
    t = beat * 60 / BPM
    return Note(t, t + dur, pitch, vel)


def test_parse_tuning():
    assert STD == [40, 45, 50, 55, 59, 64]
    assert parse_tuning("drop-d")[0] == name_to_midi("D2") == 38
    assert parse_tuning("Eb2 Ab2 Db3 Gb3 Bb3 Eb4") == parse_tuning("half-down")
    with pytest.raises(ValueError):
        parse_tuning("E2 A2")


def test_grid_roundtrip_and_extrapolation():
    g = Grid(BEATS, BPM)
    assert g.to_beat(1.25) == pytest.approx(2.5)
    assert g.to_time(g.to_beat(3.1)) == pytest.approx(3.1)
    assert g.to_beat(-0.25) == pytest.approx(-0.5)          # before the first beat
    assert g.to_beat(BEATS[-1] + 1.0) == pytest.approx(len(BEATS) - 1 + 2)


def test_grouping_quantizes_and_merges_chords():
    notes = [note(0, 45), note(0.02, 52), note(1.01, 57), note(1.24, 60)]
    evs = group_events(notes, Grid(BEATS, BPM), subdivisions=4)
    assert [e.slot for e in evs] == [0, 4, 5]
    assert evs[0].pitches == [45, 52]


def _frets(pitches):
    evs = group_events([note(0, p) for p in pitches], Grid(BEATS, BPM))
    return assign_fingerings(evs, STD)[0].fingering


def test_open_chord_shapes():
    # A minor: x02210
    assert _frets([45, 52, 57, 60, 64]) == {1: 0, 2: 2, 3: 2, 4: 1, 5: 0}
    # E minor: 022000
    assert _frets([40, 47, 52, 55, 59, 64]) == {0: 0, 1: 2, 2: 2, 3: 0, 4: 0, 5: 0}


def test_unplayable_chord_drops_quietest_note():
    # two notes that only exist on the low E string can't sound together
    evs = group_events([note(0, 41, vel=0.9), note(0, 42, vel=0.3)], Grid(BEATS, BPM))
    ev = assign_fingerings(evs, STD)[0]
    assert ev.pitches == [41] and ev.fingering == {0: 1}


def test_melody_has_no_big_hand_jumps():
    # A minor pentatonic run: A C D E G A. The exact positions follow players' habits
    # (learned prior), but consecutive fretted notes must stay within reach.
    pitches = [57, 60, 62, 64, 67, 69]
    evs = group_events([note(i / 2, p) for i, p in enumerate(pitches)], Grid(BEATS, BPM))
    evs = assign_fingerings(evs, STD)
    fretted = [f for e in evs for f in e.fingering.values() if f > 0]
    assert all(abs(a - b) <= 5 for a, b in zip(fretted, fretted[1:]))


def test_downbeat_phase_shifts_bars():
    # beats every 0.5 s; the downbeat is the 2nd tracked beat -> a note on it is slot 0
    g = Grid(BEATS, BPM, phase=1)
    assert g.to_beat(0.5) == pytest.approx(0.0)
    assert g.to_time(0.0) == pytest.approx(0.5)


def test_alphatex_bars_and_chords():
    from musy.chords import Chord
    from musy.export import alphatex
    text, evs, grid = tablature([note(0, 45), note(0, 52), note(1, 64, dur=0.2)], STD, BPM, BEATS)
    tex, first_bar = alphatex(evs, STD, grid, title="t", chords=[Chord(0, 2, "Am")])
    body = tex.split("\\ts 4 4", 1)[1]
    assert first_bar == 0
    assert 'ch "Am"' in tex
    assert "(0.5 2.4).8 {d" in body       # A string open + D string 2nd fret, dotted 8th (0.4 s)
    assert body.count("|") == 1             # one bar


def test_capo_shifts_frets():
    text, evs, _ = tablature([note(0, 47)], STD, BPM, BEATS, capo=2)  # B2 = A string fret 2
    assert evs[0].fingering == {1: 0}
    assert "Capo: fret 2" in text


def test_render_layout():
    text, _, _ = tablature([note(0, 45), note(0, 52), note(1, 64)], STD, BPM, BEATS,
                           title="demo", measures_per_line=1)
    rows = [l for l in text.splitlines() if "|" in l]
    assert [r[0] for r in rows] == ["e", "B", "G", "D", "A", "E"]
    assert len({len(r) for r in rows}) == 1
    assert rows[0].startswith("e|-------------0")   # beat 2 = 5th column on high e
    assert rows[4].startswith("A|-0-")


def test_drop_quiet_simultaneous():
    notes = [Note(1.0, 1.5, 60, 0.8), Note(1.01, 1.5, 72, 0.3), Note(2.0, 2.5, 64, 0.3)]
    kept = drop_quiet_simultaneous(notes, 0.7)
    assert [n.pitch for n in kept] == [60, 64]   # the quiet note alone at 2.0 s survives
