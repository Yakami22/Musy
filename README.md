# Musy

Turn a song into guitar tabs. Give it an MP3 (or a YouTube link). Musy isolates
the guitar, transcribes it, finds the beats, bars and chords, and shows notation
and tab that follow the recording.

**Try it in Google Colab (free):**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yakami22/Musy/blob/main/musy_colab.ipynb)
Switch the runtime to a T4 GPU, run all cells, and open the link the last cell prints.

## What you get

- **Every instrument as its own track:** vocals, guitar, bass, drums, keys and
  "other" (horns, synths…), plus a click track on the detected beats
- **A multitrack mixer:** volume, mute and solo per track, live level meters,
  presets (guitar only, no guitar, no vocals, drums + bass), and export of your mix
  as MP3. Stems download individually or as a WAV zip.
- **Practice tools:** A/B and 2-bar loops (key `L`), 0.5×–1× speed without pitch
  change, the tab played by a synth
- **Notation + tab** rendered with [alphaTab](https://alphatab.net), with chord names
  and bar lines on the real downbeats, and a cursor that follows the recording.
  Click a note to jump there.
- **Playing techniques in the tab:** muted strums (x, funk scratch), bends (with
  the amount: ½, full…), vibrato (~), slides (/ \\), hammer-ons and pull-offs (h p),
  drawn in both notation and tab, with a legend of what was found in the song
- **Neck position control:** re-finger the whole tab instantly in open, middle or
  high position (the notes stay the same)
- **Downloads:** Guitar Pro (`.gp`), print/PDF, MIDI, text tab, stems
- **Hear the tab:** a "Tab synth" mixer track plays the transcription with a
  plucked-string guitar model, in time with the recording (bends, slides and
  vibrato included), so you can check it by ear. "Score synth" plays the tab
  with alphaTab's guitar sound, even with no audio.
- **Learn how the song works:** key and scale, what each chord does (I, IV, V…),
  the repeating progression, rhythm feel (syncopation, 16th-note groove), song
  sections, where on the neck it's played, a scale to improvise with drawn on a
  fretboard, and a plain-words "why it sounds good"
- **Song map and chords:** clickable sections (click to loop one) and chord lane,
  chord diagrams for every chord in the song, chord names spelled for the key
- **Library:** save songs in your browser (tab only, or with all audio tracks so
  you can mix them later), reopen them after the Colab session ends, and
  export/import them as `.musy` files to move between devices
- **Demo songs:** seven short guitar pieces (funk, rock riff, rock lead, bossa
  nova, jazz, acoustic strumming, electric) from the CC BY 4.0 GuitarSet and
  EGSet12 datasets, with a synthesized backing band
- **Count-in** before playback, and a "How it works" page explaining each step

## How it works

| Stage | Method |
| --- | --- |
| Separation (Best) | Demucs `htdemucs_ft` (vocals, drums, bass), then `htdemucs_6s` splits the rest into guitar / piano / other |
| Separation (Fast) | `htdemucs_6s` only |
| Beats & bars | [Beat This!](https://github.com/CPJKU/beat_this) beats + downbeats; librosa fallback |
| Tuning | Detects recordings that aren't at A440 and corrects them before transcription |
| Notes | High-resolution guitar transcription ([Riley, Edwards & Dixon, ICASSP 2024](https://arxiv.org/abs/2402.15258); weights: [xavriley/midi-transcription-models](https://huggingface.co/xavriley/midi-transcription-models), MIT). Spotify basic-pitch is the fallback (`--engine basic-pitch`). |
| Chords | Beat-synchronous chroma of the harmonic stems with the bass as root, Viterbi smoothing, minimum two beats |
| Techniques | Each note's pitch is followed through Spotify basic-pitch's pitch-salience map (bends, vibrato, slides). Attack strength and pick noise separate picked notes from hammer-ons/pull-offs. Unpitched percussive hits that die out fast are muted strums. |
| Fingering | Viterbi over playable shapes: compact shapes, small hand moves, a learned string prior (GuitarSet), and an optional target neck position |

## Accuracy

Two benchmarks, both scored note by note against ground truth (onset ±50 ms):

- **GuitarSet mixes** (`scripts/benchmark.py build`): 8 real guitar takes (funk, rock,
  bossa, jazz, singer-songwriter) mixed with drums, bass, organ and brass stabs.
- **EGSet12** (`scripts/benchmark.py build-egset`): 12 real electric guitar pieces by a
  professional player, with the **official tabs** (Guitar Pro). Scored as the solo
  recording and mixed into a band.

| | v1 | v2 | **v3 (now)** |
| --- | --- | --- | --- |
| GuitarSet band mix: note F1 | 0.59 | 0.66 | **0.78** |
| GuitarSet band mix: guitar stem SI-SDR | 2.5 dB | 3.9 dB | **3.9 dB** |
| EGSet12 solo: note F1 | | 0.84 | **0.90** |
| EGSet12 solo: tab F1 (note + string/fret as in the official tab) | | 0.50 | **0.54** |
| EGSet12 band mix: note F1 | | | 0.71 |
| EGSet12 band mix: tab F1 | | | 0.35 |
| Downbeats found (GuitarSet) | | 100% | **100%** |
| Chord accuracy (root + maj/min, GuitarSet) | | 86% | **85%** |

**Playing techniques** were scored on IDMT-SMT-Guitar (real recordings with hand-labelled
techniques; used only for testing, not shipped). Thresholds were tuned on two of its
guitars, and these numbers come from the **third guitar**, never used for tuning:

| Technique | Found (recall) | Right when marked (precision) | False marks on normal notes |
| --- | --- | --- | --- |
| Muted / dead notes (x) | 0.83 | 0.55 | 4.3 % |
| Vibrato | 0.39 | 0.81 | 0.4 % |
| Slides | 0.14 | 0.50 | 0.4 % |
| Bends | 0.14 | 0.47 | 0.7 % |
| Hammer-on / pull-off | (not labelled in the data) | | 2.0 % |

Technique marks are tuned to be trustworthy rather than exhaustive: a wrong mark in a
tab misleads more than a missing one. Bends and slides are often missed, and no
public dataset labels hammer-ons/pull-offs, so their detection is only checked for
false alarms.

What the numbers mean:
- **Notes are now mostly right.** On a solo recording, 9 out of 10 notes are found
  with the right pitch and timing.
- **Strings and frets are the hard part.** The same note can be played in several places,
  and audio barely tells them apart. With perfect notes as input, the automatic
  fingering matches the official EGSet12 tab 65% of the time. Choosing the right
  neck position for each piece raises that to 75%, which is what the position control is for.
- **Dense band mixes still lose notes.** Recall drops when organ or horns share the
  guitar's register. Use the Guitar track in the mixer to check by ear.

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
musy song.mp3 --tuning drop-d --capo 2 --position high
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
python scripts/techniques_eval.py transcribe <IDMT-SMT-GUITAR_V2 dir> /tmp/idmt   # techniques
python scripts/techniques_eval.py score <IDMT-SMT-GUITAR_V2 dir> /tmp/idmt test
```

Credits: the fingering prior in `musy/data/string_prior.json` holds note counts per
(string, fret) from GuitarSet (Xi et al., ISMIR 2018, CC BY 4.0). Benchmarks also use
EGSet12 (Zenodo 11406378, CC BY 4.0). The guitar transcription weights are by Xavier
Riley et al. (MIT).
