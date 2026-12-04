from musy import theory as T


def chords(*labels, beat=2.0):
    return [{"start": i * beat, "end": (i + 1) * beat, "label": l} for i, l in enumerate(labels)]


def test_parse_and_roman():
    assert T.parse_chord("Bbm7") == (10, "m7")
    assert T.parse_chord("N") is None
    assert T.roman("G", 0) == "V"
    assert T.roman("Am", 0) == "vi"
    assert T.roman("Bb7", 0) == "bVII7"
    assert T.roman("F7", 0) == "IV7"


def test_key_detection_major_and_minor():
    assert T.detect_key(chords("C", "G", "Am", "F") * 3, [])["name"] == "C major"
    k = T.detect_key(chords("Am", "Dm", "E7", "Am") * 3, [])
    assert k["name"] == "A minor"


def test_spelling_follows_key():
    assert T.spell(10, 5, "major") == "Bb"     # F major uses flats
    assert T.spell(6, 7, "major") == "F#"      # G major uses sharps


def test_chord_loop_finds_the_cycle():
    seq = ["C", "G", "Am", "F"] * 4
    assert T.chord_loop(seq) in (["C", "G", "Am", "F"], ["G", "Am", "F", "C"], ["Am", "F", "C", "G"], ["F", "C", "G", "Am"])
    assert T.chord_loop(["Cm7", "F7"] * 6) in (["Cm7", "F7"], ["F7", "Cm7"])


def test_famous_progressions_are_named():
    r = {"chords": chords("C", "G", "Am", "F") * 3, "notes": [], "beats": [], "events": []}
    assert T.explain(r)["progression"]["name"] == "the 'pop' progression"
    funk = {"chords": chords("Cm7", "F7") * 6, "notes": [], "beats": [], "events": []}
    x = T.explain(funk)
    assert x["key"]["name"] == "C minor"
    assert x["progression"]["name"] == "the Dorian vamp"
    roles = {c["chord"]: c["role"] for c in x["chords"]}
    assert "Dorian" in roles["F7"]


def test_improvisation_box_contains_only_scale_notes_and_roots():
    imp = T.improvisation({"tonic": 9, "mode": "minor"}, T.STANDARD)  # A minor pentatonic
    assert imp["scale"] == "A minor pentatonic"
    pcs = {(T.STANDARD[p["string"]] + p["fret"]) % 12 for p in imp["positions"]}
    assert pcs <= {9, 0, 2, 4, 7}
    assert any(p["root"] and p["string"] == 0 and p["fret"] == 5 for p in imp["positions"])  # A at fret 5


def test_rhythm_feel():
    beats = [i * 0.5 for i in range(40)]
    sixteenths = [{"start": i * 0.125, "end": i * 0.125 + 0.1, "pitch": 60} for i in range(1, 120, 2)]
    r = T.rhythm(sixteenths, beats, 0)
    assert "16th" in r["feel"]
    on = [{"start": i * 0.5, "end": i * 0.5 + 0.3, "pitch": 60} for i in range(30)]
    assert "on the beat" in T.rhythm(on, beats, 0)["feel"]
