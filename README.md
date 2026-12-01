# Musy

Turn a song into guitar tabs. Give it an MP3 (or any audio file) or a YouTube
link; Musy separates the instruments with [Demucs](https://github.com/adefossez/demucs),
transcribes the guitar stem with Spotify's [basic-pitch](https://github.com/spotify/basic-pitch),
and writes ASCII tablature.

```
[0:00.5]  bar 1
e|-------------------0-----3--------0--------------|-------------------------------------------------|
B|-------1-----3-----------------------3-----------|-------1-----3-----1-----------------------------|
G|-2-----------------------------------------------|-2-----------------------2-----------0-----------|
D|-------------------------------------------------|-------------------------------------------------|
A|-------------------------------------------------|-------------------------------------------------|
E|-------------------------------------------------|-------------------------------------------------|
```

## How it works

1. **Input** – local files are decoded with ffmpeg; URLs are fetched with yt-dlp.
2. **Separation** – Demucs `htdemucs_6s` splits the mix into drums, bass, vocals,
   guitar, piano and other.
3. **Transcription** – basic-pitch (ONNX model) turns the guitar stem into note
   events, limited to the range of the chosen tuning. Notes much quieter than
   another note starting at the same moment are dropped: they are usually
   bleed from other instruments or overtones.
4. **Rhythm** – librosa tracks beats on the full mix; onsets snap to a 16th-note grid.
5. **Fingering** – every note or chord gets a string/fret. A Viterbi search over
   all playable shapes prefers compact chord shapes and lower positions, and
   penalizes big jumps of the fretting hand between consecutive events.
6. **Output** – per song, under `output/<title>/`:
   - `tab.txt` – the tablature (also printed to stdout)
   - `guitar.mid` – transcribed notes as MIDI
   - `notes.json` – notes and chosen fingerings
   - `stems/*.wav` – every Demucs stem
   - `mix.wav` – the decoded input

## Install

Requires Python 3.10+ and ffmpeg.

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio
pip install -e .
pip install --no-deps basic-pitch
```

`basic-pitch` must be installed with `--no-deps`. Its package metadata pins
`numpy<1.24` and TensorFlow, which don't install on current Python. Musy runs
its bundled ONNX model through `onnxruntime`, which is a regular dependency.
(Drop the `--index-url` line if you have a CUDA GPU and want the CUDA build of torch.)

## Usage

```bash
musy song.mp3
musy "https://www.youtube.com/watch?v=..." --start 30 --duration 20
musy song.mp3 --tuning drop-d --capo 2
musy guitar_only.wav --no-separate          # already a solo guitar recording
```

Useful options (`musy --help` for all):

| option | meaning |
| --- | --- |
| `--start`, `--duration` | process only part of the song (separation is the slow step) |
| `--tuning` | `standard`, `drop-d`, `half-down`, `full-down`, `drop-c`, `dadgad`, `open-g`, `open-d`, or notes like `"D2 A2 D3 G3 B3 E4"` |
| `--capo N` | write frets relative to a capo |
| `--onset-threshold`, `--frame-threshold` | raise to get fewer, more confident notes |
| `--min-relative-velocity` | bleed/overtone filter (default 0.7, 0 disables) |
| `--bpm` | override tempo detection |
| `--subdivisions 2` | coarser 8th-note grid |
| `--cookies-from-browser firefox` | pass browser cookies to yt-dlp if YouTube refuses the download |

YouTube often blocks downloads from cloud/datacenter IPs (HTTP 403). From a home
connection it normally works; otherwise try `--cookies-from-browser`, or download
the audio yourself and pass the file.

## Testing

```bash
pytest                                     # unit tests for tuning, grid, fingering, rendering
python scripts/make_test_song.py /tmp/t     # 16 s synthetic song with a known guitar part
musy /tmp/t/test_song.mp3 -o /tmp/out
python scripts/evaluate.py /tmp/t/test_song_truth.json /tmp/out/test_song/notes.json
```

## Limitations

- Demucs's guitar stem is the weakest of its six; leakage from keys and pads
  shows up as extra notes. Expect a draft tab to correct by ear, not a finished one.
- Strummed chords often lose some inner notes.
- The tab shows onsets only (no note lengths, bends, slides or palm mutes), and
  assumes 4/4 with beat 1 on the first tracked beat.

## Web app

**Try it in Google Colab (free, public link):**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yakami22/Musy/blob/main/musy_colab.ipynb)
Run all cells, then open the `gradio.live` link the last cell prints.

To run it locally:

```bash
pip install -e ".[web]"
musy-web                 # http://127.0.0.1:7860
```

Upload a file or paste a link, pick tuning/capo/sensitivity, and get the tab,
the separated guitar track and downloadable `tab.txt` / `guitar.mid` / `notes.json`.

### Hosting on Hugging Face Spaces

`space/` holds the Space config (Python 3.10, CPU torch, ffmpeg). To deploy with a
Hugging Face write token in `HF_TOKEN`:

```bash
python scripts/deploy_space.py <hf-user>/musy
```
