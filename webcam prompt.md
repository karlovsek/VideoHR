You are an experienced Python and computer-vision engineer working in the existing **VideoHR** repository
(Windows 11, CPU-only Intel Core Ultra 7 155H, Python 3.11 venv in `.venv`, Gradio 6.x). Read `CLAUDE.md`,
`README.md` and `docs/RESEARCH.md` first. The project estimates heart rate (rPPG), a signal confidence and a
within-clip arousal index from video files and YouTube URLs. Your task is to add **live webcam analysis** to
the Gradio page (`app.py`).

## Goal

A new **"Live webcam"** tab in the web UI. The user allows camera access and sees a live preview with the same
overlay as the annotated video: face box, ROI outlines, BPM, confidence and arousal bar, plus a 30 s pulse
sparkline. When they press **Stop**, they get the same outputs as a file run: `summary.md/json`,
`timeseries.csv` and `timeline.png` in `output/webcam_<timestamp>/`. Optionally they also get a recording.
The existing file/URL tab must keep working unchanged.

## Step 1: research and measure before you build

The pipeline is batch and needs a **steady frame rate**: POS/CHROM and the spectral HR estimate assume
uniform sampling, and you need at least ~15 fps for usable rPPG (25-30 fps is better). Before writing
the feature, write a small throwaway benchmark and report the numbers to me. Compare these capture paths:

1. **Browser webcam via Gradio streaming** (`gr.Image(sources=["webcam"], streaming=True)` with `.stream(...,
   stream_every=..., time_limit=...)`). Measure the frame rate and timestamp jitter that actually reach Python.
2. **WebRTC streaming** (e.g. the `fastrtc` / `gradio-webrtc` package) if (1) is too slow or too jittery.
3. **Server-side capture** with `cv2.VideoCapture(0, cv2.CAP_DSHOW)`, which works because the app runs on
   the same machine as the camera. Its preview frames are pushed to the page.

Recommend one capture path as primary, with a reason, and keep a fallback. Also measure how long one
`FaceTracker.process` call takes at 640 px, so we know the whole loop can keep up in real time.

## Step 2: architecture constraints

- **Reuse, don't fork, the signal code.** Add an incremental engine (e.g. `vhr/live.py`, class `LiveAnalyzer`)
  that keeps one `face.FaceTracker` open and accumulates per-frame measurements (ROI RGB, bbox, polys,
  blink, pose) in ring buffers. Use the **real capture timestamps**. Once per second it should resample
  the last `window_s` (+ margin) onto a uniform grid at a nominal fps, then call the existing
  `rppg.extract_pulse`, `rppg.estimate_hr`, `hrv`, `stress.confidence` and `stress.arousal`. Use only
  the newest estimate for the display. Refactor a shared helper out of `pipeline.run` if needed, and
  keep `pipeline.run`'s behaviour and outputs identical.
- **MediaPipe VIDEO mode needs strictly increasing timestamps** (ms). Derive them from the capture
  clock and never repeat one.
- **Arousal baseline:** in files it is the whole clip. Live, there is no whole clip, so use an
  expanding baseline. Show "Calibrating..." with a progress indicator for the first ~60 s of reliable
  signal, then score against everything seen so far. Document the formula in `docs/RESEARCH.md` §5.
- Run processing off the UI thread so a slow frame drops frames instead of queueing up latency. Keep
  end-to-end preview latency under ~300 ms, and show the measured input fps and processing fps on the overlay.
  If the effective fps falls below 15, grey out the BPM with a clear warning.
- Reuse `render.Overlay` for drawing. Don't make a second overlay style.
- On Stop, build the reports through the existing `report` module. Timestamps are seconds since the
  session started.
- Handle these cases cleanly: camera denied or missing, camera already in use, no face, multiple faces
  (keep the existing main-subject hysteresis), and Stop/Start pressed repeatedly. Close the camera and
  the FaceTracker every time.

## Privacy and framing

- Frames stay in memory and are processed locally. Nothing is written to disk unless the user ticks
  **"Save recording"** (default off). Reports contain only the numeric series.
- Keep the "**not a lie detector**" notice on the live tab as well. Arousal is relative to the person's
  own baseline in this session.
- Bind only to `127.0.0.1`. Browsers allow camera access on localhost without HTTPS. Don't add
  `share=True` or remote access.

## Tests and verification

- Add unit tests with no camera. Feed `LiveAnalyzer` a synthetic face-colour stream with **jittered
  timestamps** (e.g. 30 fps ±20 % with occasional dropped frames) and a known HR (55/72/110 BPM). Assert
  that it recovers the HR within ±3 BPM after the window fills, and that confidence stays low on
  noise-only input.
- Add a consistency test. Replaying a recorded file through `LiveAnalyzer` must give a BPM track close
  to `pipeline.run` on the same file (median absolute difference ≤ 2 BPM on reliable seconds).
- `python -m pytest tests -q` must pass.
- Start `python app.py`, open the live tab and confirm it runs for at least 2 minutes without growing
  latency or memory. Report the measured fps and latency.

## Deliverables

1. The Step 1 benchmark results and your capture-path recommendation (ask me before you build if the
   numbers change the plan).
2. `vhr/live.py`, the new UI tab in `app.py`, any new dependency pinned in `requirements.txt`, and tests.
3. Updated `README.md` (usage, limitations: lighting, motion, laptop webcam auto-exposure and white
   balance) and `docs/RESEARCH.md` (live baseline, resampling). Update `CLAUDE.md` if the architecture
   section changes.
4. Tip to include in the README: turn off webcam auto-exposure, auto white balance and background or
   beauty effects (e.g. Windows Studio Effects), because they modulate skin colour and corrupt rPPG.
   If you can do it with OpenCV for the server-side path, lock exposure and white balance in code.
