# VideoHR - camera-based heart rate & physiological arousal

VideoHR takes a **YouTube URL** or a **local video** and estimates, from the face alone:

- **Heart rate (BPM)** via remote photoplethysmography (rPPG: tiny skin-colour changes per heartbeat)
- **Confidence (0-100 %)**: how much the measurement can be trusted right now
- **Arousal index (0-100)**: physiological activation relative to the person's own baseline in the clip
  (heart rate, HRV, pulse jumps, blink rate, head motion)

It writes an **annotated video** (face box, BPM, confidence, arousal bar, 30 s pulse sparkline,
original audio) and a **summary** (mean/min/max BPM, largest pulse jumps with timestamps).

> **This is not a lie detector.** No physiological signal reliably indicates deception; arousal
> rises with stress, anger, excitement, speaking or simply being accused. See
> [docs/RESEARCH.md](docs/RESEARCH.md) for the reasoning, tool comparison and all score formulas.

Everything runs locally on the CPU (no NVIDIA GPU needed). On an Intel Core Ultra 7 155H a
720p video is processed at **~1.1-1.3x real-time** including rendering of the annotated video.

## Installation (Windows)

Requirements: **Python 3.11** (MediaPipe has no wheels for 3.14 yet; 3.12 also works) and **ffmpeg**.

```powershell
# 1. ffmpeg (needed by yt-dlp to merge YouTube streams and to encode the output video)
winget install Gyan.FFmpeg          # then open a new terminal; check with: ffmpeg -version

# 2. virtual environment + dependencies
cd C:\Users\<you>\Documents\VideoHR
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The two small model files (MediaPipe FaceLandmarker ~3.7 MB, OpenCV YuNet ~0.2 MB) are downloaded
automatically into `models/` on the first run.

## Usage

### Web UI

```powershell
python app.py              # opens http://127.0.0.1:7860
```

Paste a YouTube URL **or** upload a file, optionally set start/end (`90`, `1:30`, `1:02:03`), choose
the rPPG method and analysis width, then press **Analyze**. You get the annotated video, the summary,
a timeline plot and downloadable JSON/CSV/Markdown files.

### Command line

```powershell
python analyze.py --url "https://www.youtube.com/watch?v=VIDEO_ID"
python analyze.py --file "C:\videos\interview.mp4" --start 1:00 --end 3:00
python analyze.py --file video.mp4 --method chrom --no-video        # summary only, fastest
```

| Option | Default | Meaning |
|---|---|---|
| `--url` / `--file` | (one required) | YouTube (any yt-dlp site) URL or local video |
| `--start`, `--end` | whole video | clip in seconds, `mm:ss` or `hh:mm:ss` |
| `--method` | `pos` | rPPG algorithm: `pos` (most robust), `chrom`, `green` (baseline) |
| `--window` | `10` | spectral window in seconds (longer = smoother, slower to react) |
| `--analysis-width` | `640` | frame width for face detection (lower = faster; landmarks and colour always use full resolution) |
| `--output-width` | source | width of the annotated video (e.g. `854` to speed up encoding) |
| `--no-video` | off | skip the annotated video (roughly 2x faster) |
| `--no-blinks` | off | disable blink analysis |
| `--out` | `output/` | output root folder |

YouTube downloads (max 720p) are cached in `data/downloads/`, so repeated runs on the same URL
start immediately.

### Live app (webcam or saved video)

```powershell
python live_app.py         # or double-click "VideoHR Live.bat"
```

A native desktop app that shows heart rate, confidence and arousal live over the video, with a
side panel and a 2-minute trend chart. At the end of a session it writes the same reports as
`analyze.py` (`summary.json/md`, `timeseries.csv`, `timeline.png`) and shows a summary.

**Saved videos.** Choose **Video file...** as the source (last entry of the *Source* list), or drop
a video file (`mp4`, `avi`, `mov`, `mkv`, `webm`, `wmv`) onto the window. Then:

- **Start / End** (optional): clip in seconds, `mm:ss` or `hh:mm:ss`, as with `--start/--end`.
- **Speed**: *Real time* plays the video like a player (it slows down if the computer cannot keep
  up; frames are never skipped). *As fast as possible* gives the same result sooner.
- **Sound**: plays the video's sound (on by default; *Real time* only). It follows the picture,
  through pause and jumps, so it stays in sync even when the analysis makes playback slower than
  real time (the sound then stutters). The voice is analysed whether this is on or off.
- **Save annotated video**: writes `annotated.mp4` with the overlay on every frame and the
  original audio.
- **Pause** (button or `P`) and the **position slider** under the video. A jump restarts the
  analysis from the new position, and the report covers the part played since the last jump.
- At the end of the video (or on *Stop*) the reports are written to
  `output/<video name>_<timestamp>/`, with times referring to the source video.

The heart rate matches `analyze.py` on the same clip (live 0:20-1:20 of a test video: median
difference 0.2 BPM on reliable seconds). Compression limits rPPG on saved videos (see
Limitations).

**Voice, facial expression and breathing (desktop app only).** The side panel, the overlay and the
session report add three channels that the web app and `analyze.py` do not have:

- **Voice**: pitch (Hz), loudness, speech share and syllable rate. A webcam session uses the
  microphone chosen under **Mic** (or *Off*); a saved video uses its own audio track. The app also
  checks whether the **tracked face is the one speaking** (its jaw movement follows the loudness):
  the panel shows *speaking 180 Hz*, *other speaker* (someone off-screen, e.g. a reporter) or
  *silent*. While the tracked person speaks, pitch and loudness feed the arousal score (weight 15 %).
  Audio is analysed in memory only. It is saved only when recording (**Record** or **Save
  recording**, below), as the sound track of `recording.mp4`. Audio survives video compression
  much better than the pulse colour does.
- **Facial expression**: *smile*, *frown*, *brow raise*, *lip press*, *gaze away* or *eyes closed*,
  from the MediaPipe blendshapes. These describe facial movements, **not emotions**, and they do not
  enter the arousal score.
- **Breathing (experimental, unvalidated)**: breaths per minute from chest/shoulder motion below
  the face and from head bob. Shown only when both give a clear, consistent rhythm. Talking breaks
  the rhythm, and on compressed YouTube clips the motion is usually too weak (no reliable seconds
  in our tests), so expect "--" there. A webcam with the shoulders in view is the intended use.

**Pulse map (desktop app only): where on the face the pulse comes from.** A grid of about 50 small
skin patches (forehead, cheeks, nose, chin; eyes, brows and lips excluded) follows the face. Every
second each patch's pulse is extracted with the chosen method and scored by how clearly it beats at
the **heart rate shown**: blue = little pulse (about the noise level, -7 dB SNR or less), red = a
clear pulse (+3 dB or more). The face picture beside the heart rate always shows it; the
**Pulse map** checkbox also draws it over the live video (preview only, never into saved videos).
Blue areas usually mean hair or a beard, shadow, glare or glasses frames, the face edge (background
mixed in) or movement (the mouth while talking). Point the light at the face and keep hair off the
forehead until the forehead and cheeks turn warm. The map shows signal quality, not feelings.

**Hand heart rate (desktop app only, "Track hands", off by default).** When a hand is visible, the
app also reads the pulse from the hand's skin (palm and fingertips, outlined in cyan) as a second,
independent measurement of the same heart. Hold one hand still with the **palm towards the camera**
(the palm side gives the stronger signal); keep it off the face. The side panel shows
`HAND 74 BPM - 2 dB` and whether it agrees with the face, or why there is no hand value (*no hand*,
*hand moving*, *weak hand signal*, *hand covers face*). When face and hand agree within a few BPM
the confidence rises (up to x1.2); when they clearly differ (10 BPM or more) it falls, because one
of the two readings must be disturbed. The heart rate shown is always the face's. Reports get the
columns `hand_bpm`, `hand_snr`, `hand_valid`, `hand_motion`, `face_hand_delta` and a *Hand*
line in the summary. It costs CPU: a second model runs on every 2nd frame,
which made file processing about 45 % slower in our test (still faster than real time at 720p). Agreement
only says that two skin sites show the same pulse; like everything here it says nothing about
truthfulness - this is **not a lie detector**.

## Video magnification (MIT EVM and phase-based)

A second tool reveals invisible changes in a video: the **pulse colour** of a face
(Eulerian colour magnification) or **tiny motions** such as the wrist pulse (linear EVM or the
phase-based **Riesz pyramid**). It reproduces the MIT SIGGRAPH 2012 results; research notes,
state of the art and validation are in [docs/MAGNIFICATION.md](docs/MAGNIFICATION.md).

```powershell
python scripts/evm_reproduce.py                 # download MIT videos, reproduce + compare all cases
python magnify.py --list                        # presets
python magnify.py --file data/evm_ref/face.mp4  --preset face        --side-by-side   # like face.wmv
python magnify.py --file data/evm_ref/wrist.mp4 --preset wrist       --side-by-side   # like wrist.wmv
python magnify.py --file data/evm_ref/wrist.mp4 --preset wrist-riesz --side-by-side   # phase-based
python magnify.py --file my_clip.mp4 --preset pulse-auto --stabilize --start 0:10 --end 0:25 --side-by-side
```

| Option | Meaning |
|---|---|
| `--preset` | `face`, `face2-color`, `face2-motion`, `wrist`, `baby`, `baby2` (MIT parameters), `wrist-riesz`, `face2-riesz`, `pulse-color`, `pulse-auto` |
| `--method` / `--alpha` / `--fl` / `--fh` / ... | override any preset parameter (`color`, `iir`, `butter`, `riesz`) |
| `--side-by-side` | original and magnified next to each other |
| `--face-mask` | magnify facial skin only (moving background, talking person) |
| `--stabilize` | colour only: align the face before magnifying (moving head); with `pulse-auto` the band is set from the rPPG heart rate |
| `--max-width` | downscale first; the clip is processed in memory, so keep it short (<= ~30 s) |

The same tool is available in the web UI under the **Video magnification** tab. Outputs go to
`output/magnify/`. Requirements: a steady camera; for colour, a reasonably still face.

## Choosing the rPPG method (`--method`, or *Method* in the apps)

| Method | Use it when | Movement | Light changes |
|---|---|---|---|
| **POS** (default, recommended) | always, as the default | best | best |
| **CHROM** | second opinion, or when POS stays unreliable under warm / coloured light | good | good |
| **GREEN** | only as a baseline for comparison (still face, bright even light) | poor | poor |

- **POS** (Wang et al. 2017) projects the colour signal onto a plane orthogonal to the skin tone,
  so brightness changes from movement, shadows or auto exposure cancel while the pulse remains.
  It assumes no particular skin tone, which makes it the most robust classical method.
- **CHROM** (de Haan & Jeanne 2013) combines two colour-difference signals built on a fixed
  skin-tone model; it performs close to POS and can be slightly better or worse depending on the
  light colour.
- **GREEN** (Verkruysse et al. 2008) uses only the green channel (strongest blood absorption)
  and removes no motion or lighting changes; any movement or talking swamps the pulse.

The recording conditions matter more than the method: light the face from the front, keep it
large in the frame and still, and switch off camera effects. Compare methods by the mean
confidence in the summary; values below 40 % confidence should not be interpreted with any method.

## Outputs

Each run creates `output/<video-name>_<timestamp>/`:

| File | Content |
|---|---|
| `annotated.mp4` | H.264 video with overlay and original audio (plays in browsers) |
| `summary.md` / `summary.json` | mean/min/max BPM, confidence, arousal distribution, peak arousal, top 5 pulse jumps with timestamps, why confidence was low (share of unreliable seconds per reason) |
| `timeseries.csv` | one row per second: BPM, raw BPM, SNR, confidence and its four terms (`q_face`, `q_snr`, `q_motion`, `q_agree`), `static_frac`, `limiting_factor`, arousal + label, RMSSD, SDNN, blink rate, motion, per-ROI BPM/SNR, arousal components |
| `timeline.png` | BPM (reliable parts highlighted), confidence and arousal over time |

All timestamps refer to the **source video** (not the start of the clip).

### Reading the overlay

- **HR** in white = reliable; in **grey** = confidence below 40 %, do not interpret.
- **Conf**: green >= 60 %, amber 40-60 %, red < 40 %.
- **Arousal**: 50 = the person's typical level in this clip. *Calm* < 55, *Elevated* 55-70,
  *High* >= 70, *Unreliable* when confidence < 40 % (the score is then pulled toward 50).
- When confidence is low, a grey line under the arousal bar names the main reason: *no face*,
  *head motion*, *weak pulse signal*, *regions disagree* (forehead and cheeks give different
  heart rates) or *static scene (compression)* (the video encoder repeated the skin pixels
  unchanged from frame to frame, so the pulse colour change is not in the file).
- The face box colour follows the arousal label; the thin outlines show the forehead/cheek
  regions the pulse is measured from.

**Recording the camera for later analysis.** A webcam session can save the camera video together
with the microphone sound:

- **● Record** (next to *Start*) records without analysis: no face tracking, overlay or report,
  so the computer only encodes. The preview shows *REC* and the elapsed time.
- **Save recording** records during a normal live-analysis session; the report is written as usual.

The status bar shows `● REC 01:23 · 412 MB · 0 dropped` while recording. On *Stop* the folder
`output/recording_<timestamp>/` (or `webcam_<timestamp>/`) holds `recording.mp4` (video + sound)
and `recording.json`. The summary dialog then offers **Analyse recording**, which switches to
*Video file...* mode with the recording selected: press *Start*. Or run
`python analyze.py --file output/.../recording.mp4`.

**Quality** applies to both:

| Quality | Encoding | Size at 720p30 | Pulse after encoding |
|---|---|---|---|
| Lossless | H.264 `-qp 0`, 4:4:4 | ~2 GB/min (synthetic) | kept exactly (r = 1.00) |
| **Near-lossless** (default) | H.264 CRF 12, intra-only (`-g 1`), 4:2:0 | ~150-200 MB/min (real webcam: 157) | kept (r = 0.997) |
| Compact | H.264 CRF 26, `ultrafast` | small | mostly lost (r = 0.21) |

*Pulse after encoding*: correlation of a skin patch's mean green with the source in a synthetic
test with a 0.6-grey-level colour wave (`tests/test_camera.py`). Near-lossless codes every frame on
its own, so a still face cannot become "skip" blocks, the compression that removes the pulse on
YouTube. Lossless files are huge and do not play in every player. Compact suits watching only. All
three encode at 300+ fps at 720p on this laptop, so recording never slows the analysis. Before it
starts, the app warns if less than ~10 minutes fit on the disk.

The video runs on the **capture clock**: each frame goes to the slot of its capture time. When the
camera delivers fewer frames than its nominal rate (low light), the last frame is repeated; early
frames are dropped. The video therefore always lasts as long as the session, and the sound, which is
stamped on the same clock, stays in sync. `recording.json` lists the start time, length, size,
quality, camera, microphone, the audio offset, and frames written / repeated / dropped. A few
repeated frames are normal: webcams often run slightly below their nominal rate (the test
camera ran at ~28.7 instead of 30 fps).

### Best sources

1. **Live camera feed** (`live_app.py`): frames are not inter-frame compressed, so even a perfectly
   still face keeps its pulse signal; stillness then helps. Lock auto-exposure and white balance
   if the camera allows it, use steady, even light, and avoid strong MJPEG compression at high
   resolutions.
2. **High-bitrate video files** (original recordings, not re-encoded).
3. **YouTube and other streamed video** works only partly. While people talk or move, the encoder
   sends more data and roughly 20-50 % of seconds are reliable in our tests. In static shots
   (subject sitting still, eyes closed), at low bitrates and with beauty filters or heavy
   make-up, the pulse is compressed away: the outputs then report *Static scene (video
   compression)* and low confidence is the correct result.

## How it works (short)

1. **Face**: OpenCV YuNet finds all faces; the main subject (large and central, with hysteresis
   so it does not jump between people) is cropped and MediaPipe FaceLandmarker places 478 landmarks.
2. **Signal**: mean skin colour of forehead and both cheeks per frame -> **POS** projection ->
   0.7-3.5 Hz band-pass -> 10 s sliding spectrum every second -> SNR-weighted fusion of the regions.
3. **Scores**: confidence from SNR, face visibility, head motion and region agreement; arousal from
   robust z-scores of HR, RMSSD, pulse jumps, blink rate and motion relative to the clip baseline.
4. **Render**: overlay drawn with OpenCV, piped into ffmpeg (H.264 + original audio).

## Tests

```powershell
python -m pytest tests -q
```

Synthetic-signal tests check that POS/CHROM/GREEN recover known heart rates (55/72/110 BPM),
that POS/CHROM cancel luminance motion artefacts, that the confidence and arousal scores behave
as designed, and that noise-only input is almost never classified as reliable.

## Limitations

- Accuracy has **not been validated against a contact pulse reference**. On compressed YouTube
  footage typically 20-70 % of seconds reach the reliability threshold; treat the rest as unknown.
- One subject at a time; camera cuts and speaker changes reset tracking and lower confidence.
- Heavy compression, beauty filters, make-up, strong stage lighting, talking and laughing all
  degrade the signal. Small faces (< ~80 px wide) give weak signals and unreliable blink counts.
- HRV (RMSSD) from 30 fps compressed video is coarse and used only as soft evidence.
- The arousal score is relative within a clip; it cannot be compared across people or videos.
