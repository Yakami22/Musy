# Musy

Turn a song into guitar tabs. Give it an MP3 (or a YouTube link). Musy isolates
the guitar, transcribes it, finds the beats, bars and chords, and shows notation
and tab that follow the recording.

**Try it in Google Colab (free):**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yakami22/Musy/blob/main/musy_colab.ipynb)
Switch the runtime to a T4 GPU, run all cells, and open the link the last cell prints.

## What you get

- **Notation + tab** rendered with [alphaTab](https://alphatab.net), chord names above the bars,
  bar lines on the real downbeats
- **A cursor that follows the recording**; click any note to jump there
- **Audio sources:** full mix, guitar only, everything *except* the guitar (a backing
  track to play along with), or the tab played by a synth, at 0.5×–1× speed
- **Chord timeline**
- **Downloads:** Guitar Pro (`.gp`), print/PDF, MIDI, text tab, the isolated guitar
  (WAV) and the backing track (MP3)

## How it works

| Stage | Method |
| --- | --- |
| Separation (Best) | Demucs `htdemucs_ft` removes drums, bass and vocals, then `htdemucs_6s` splits what is left into guitar / piano / other |
| Separation (Fast) | `htdemucs_6s` only |
| Beats & bars | [Beat This!](https://github.com/CPJKU/beat_this) (beats + downbeats), cleaned up; falls back to librosa |
| Notes | Spotify [basic-pitch](https://github.com/spotify/basic-pitch) (ONNX), limited to the guitar's range; quiet notes that start alongside a louder one are dropped as bleed/overtones |
| Chords | Beat-synchronous chroma of the harmonic stems, with the bass stem weighting the root; Viterbi smoothing that prefers changes on bar lines |
| Fingering | Viterbi over every playable string/fret shape: compact shapes, small hand movements, plus a prior learned from how real players finger each note (GuitarSet) |

## Accuracy

`scripts/benchmark.py` mixes real guitar recordings from
[GuitarSet](https://zenodo.org/records/3371780) (annotated with every note's string
and fret) with drums, bass, organ and brass-like stabs. That's the hard case of a
band record with horns, like funk or soul. Eight 20-second excerpts (funk, rock,
bossa nova, jazz, singer-songwriter):

| Metric | v1 | v2 |
| --- | --- | --- |
| Guitar stem quality (SI-SDR) | 2.5 dB | **3.9 dB** |
| Note precision | 0.60 | **0.71** |
| Note F1 (onset ±50 ms + pitch) | 0.59 | **0.66** |
| Tab F1 (note **and** string/fret right)¹ | 0.37 | **0.43** |
| Downbeats found | n/a | **100%** |
| Chord accuracy (root + major/minor) | n/a | **86%** |

¹ The fingering prior is learned from the *other* GuitarSet players. The
string choice alone, given perfect notes: 76% → 80% for chord parts and 45% → 62%
for solos, on players the prior never saw.

The same transcription run on the clean, unseparated guitar scores about 0.80 note
F1, so separation is still the biggest source of error. Expect a strong draft to
correct by ear, not a finished transcription, especially for muted funk "scratch"
rhythm parts.

## Install

Requires Python 3.10+ and ffmpeg.

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio
pip install -e ".[web]"
pip install --no-deps basic-pitch
```

`basic-pitch` must be installed with `--no-deps`. Its package metadata pins
`numpy<1.24` and TensorFlow, which don't install on current Python. Musy runs its
bundled ONNX model through `onnxruntime`. With an NVIDIA GPU, install the CUDA
build of torch instead of the CPU one: Best separation then takes about a minute per song.

## Web app

```bash
musy-web            # http://127.0.0.1:7860
```

## Command line

```bash
musy song.mp3                                  # Best separation, prints the tab
musy song.mp3 --separation fast --start 30 --duration 20
musy song.mp3 --tuning drop-d --capo 2
musy guitar_only.wav --separation none         # already a solo guitar recording
```

Each song gets a folder with `tab.txt`, `tab.alphatex`, `guitar.mid`,
`notes.json` (notes, fingerings, beats, chords) and every stem.

YouTube often blocks downloads from cloud servers (HTTP 403). From a home
connection it normally works; otherwise try `--cookies-from-browser`, or upload the
audio file.

## Development

```bash
pytest
python scripts/benchmark.py build <guitarset_dir> /tmp/bench   # needs GuitarSet annotation + audio_mono-mic
python scripts/benchmark.py run   /tmp/bench /tmp/results
python scripts/benchmark.py score /tmp/bench /tmp/results
```

The fingering prior in `musy/data/string_prior.json` holds note counts per
(string, fret) from GuitarSet (Xi et al., ISMIR 2018, CC BY 4.0).
