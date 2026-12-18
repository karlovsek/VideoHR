# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

VideoHR estimates heart rate (rPPG), a signal-confidence score and a within-clip physiological
arousal index from a face in a YouTube URL or local video, and renders an annotated video plus
reports. It also includes a separate video-magnification tool (Eulerian EVM and phase-based Riesz).
Everything is CPU-only (the target machine is a ThinkPad with an Intel iGPU and no CUDA). The project
is explicitly **not a lie detector**: keep that framing in UI text and docs (reasoning in `docs/RESEARCH.md` §4).

The original requirements (in Slovene) are in `init project promt.md`. `docs/RESEARCH.md` holds the
tool choices and **all score formulas** (confidence, arousal). Update it when you change scoring.

## Environment & commands

Windows, Python 3.11 venv in `.venv` (MediaPipe has no 3.14 wheels). `ffmpeg` must be on PATH:
yt-dlp needs it to merge streams, and both renderers pipe frames into it. OpenCV (`cv2`) is not
listed in `requirements.txt`; it arrives as `opencv-contrib-python`, a dependency of mediapipe.

```powershell
.venv\Scripts\activate
pip install -r requirements.txt

python -m pytest tests -q                                   # all tests (synthetic signals, fast)
python -m pytest tests/test_rppg.py::test_clean_signal_bpm -q   # single test

python analyze.py --file video.mp4 --start 1:00 --end 3:00  # HR/arousal CLI (--url for YouTube)
python analyze.py --file video.mp4 --no-video               # reports only, ~2x faster
python app.py                                               # Gradio UI at http://127.0.0.1:7860
python live_app.py                                          # desktop app: webcam or saved video, live overlay

python magnify.py --list                                    # magnification presets
python magnify.py --file data/evm_ref/face.mp4 --preset face --side-by-side
python scripts/evm_reproduce.py [face wrist ...]            # compare our EVM vs MIT reference videos
```

There is no linter or formatter config. `tests/conftest.py` puts the repo root on `sys.path`.

## Architecture

`analyze.py` (CLI) and `app.py` (Gradio) are thin wrappers. Both build a `vhr.config.AnalysisConfig`
and call `vhr.pipeline.run(cfg, progress_cb)`, which returns a `RunResult` (out_dir, summary dict,
markdown, file paths). The progress callback is `(fraction, message)`. Errors meant for the user are
raised as `ValueError` / `FileNotFoundError` / `RuntimeError`, and both front ends catch exactly those.

`pipeline.run` is a two-pass design:

1. **Analysis pass** (`video.iter_frames` → `face.FaceTracker.process`): per frame it stores only
   small arrays: mean RGB per skin ROI (forehead, left/right cheek), bbox, ROI polygons, blink score
   and head pose (`pose`, 5 values). Full frames are not kept.
   - `FaceTracker` is two-stage. OpenCV YuNet detects all faces on the downscaled frame
     (`analysis_width`) and picks the main subject (large, central, with IoU hysteresis). The face
     crop at **full resolution** then goes to MediaPipe FaceLandmarker (478 landmarks, blendshapes
     for blinks, transformation matrix for pose). Running FaceLandmarker on the whole frame failed on
     small faces (see RESEARCH.md §2). Model files are auto-downloaded into `models/` by `face.ensure_models()`.
2. **Signal processing** on those arrays:
   - `rppg.extract_pulse` (POS / CHROM / GREEN with overlap-add, then band-pass) runs per ROI.
   - `rppg.estimate_hr` uses a sliding spectral window (`window_s`, one estimate every `step_s` = 1 s)
     and fuses ROIs weighted by SNR. It returns `HRTrack` (t, bpm, bpm_raw, snr, roi_bpm/roi_snr, fused pulse).
   - `hrv` covers peak detection → IBIs → rolling RMSSD/SDNN, plus blink onset detection and blink rate.
   - `stress.confidence` combines SNR, face visibility, head motion and ROI agreement
     (`confidence_components`), then takes a centred 5 s rolling mean. `stress.limiting_factor`
     names the weakest term per unreliable second; it is relabelled "Static scene (video
     compression)" when `static_frac` (share of skin-ROI pixels bit-identical to the previous
     frame, `video.identical_fraction`, file input only) is high.
     `stress.arousal` builds robust z-scores relative to the clip's own baseline and pulls toward 50
     when confidence is below `RELIABLE_CONF`. RMSSD only counts where confidence is reliable.
3. **Output**: `render.render_video` does a second decode of the clip, draws the overlay (interpolating
   the 1 Hz series per frame) and pipes into ffmpeg (H.264 + original audio). `report` writes
   `summary.json/md`, `timeseries.csv` (one row per second) and `timeline.png` to
   `output/<name>_<timestamp>/`.

Conventions:
- The per-second time axis `t` is relative to the clip start. Reported timestamps add `start_s`, so
  they refer to the **source video**.
- NaN marks missing data in all per-frame and per-second arrays (no face, invalid ROI). Use
  `rppg.fill_gaps` and the NaN-aware helpers rather than dropping samples, so frame alignment is kept.
- `vhr.pipeline` is imported lazily in `analyze.py`, after argument validation, to keep `--help` fast.

Desktop-only channels (not in the web app / `analyze.py`, by design): `vhr/audio.py` (voice from
the microphone or the file's audio track: pitch, loudness, speech, and whether the tracked face
speaks), `face.expression_vector` (blendshapes: smile, frown, ...; descriptive, not emotions) and
`vhr/resp.py` (breathing from chest optical flow + head bob, experimental) and `vhr/pulsemap.py`
(pulse map: a face-aligned patch grid, `FaceTracker(patches=True)` -> `FrameMeasure.patch_rgb`,
kept in a `PatchHistory` ring buffer; `LiveAnalyzer.pulse_map` = per-patch SNR at the fused f0,
preview/side panel only, not in reports; `batch_pulse` is a closed-form batched POS/CHROM that
must stay equal to `rppg.pos`/`rppg.chrom`, tested) and `vhr/hands.py` ("Track hands", default
off: MediaPipe HandLandmarker, palm + 5 fingertip ROIs, a second pulse measurement of the same
heart). `HandTracker` runs in `LiveWorker` **independently of the face** (also in frames without
one), so its `HandMeasure` is passed separately: `LiveAnalyzer(hands=True).add(t, m, chest,
hand=...)`, not attached to `FrameMeasure`. Hand HR uses the same rppg functions; agreement with
the face enters confidence as `q_hand` (`stress.confidence_components(hand_bpm=, hand_valid=)`,
`pipeline.analyze_signals(hand=)`); the reported HR stays the face's. `LiveAnalyzer` computes
them per tick and `live.session_extras` / `live.hand_track` compute them for the report. Shared
modules only take optional, default-off additions for them (`stress.arousal(voice=None)`,
`pipeline.analyze_signals(voice=None, hand=None)`, extra `render.Overlay` keys and
`draw_at(hand=None)`), so the web output stays unchanged.

`live_app.py` (PySide6 desktop app) runs `LiveWorker` on a frame source: `vhr.camera.Camera`
(webcam) or `vhr.filesource.FileSource` (saved video). `FileSource` mirrors `Camera`'s interface
(`open/start/get_all/stop`, `fps`, `size`, `messages`) but stamps frames with **video time**,
never drops frames, and adds `pause/resume/seek` (a seek bumps `Frame.generation`, and the worker
starts a fresh `LiveAnalyzer`). So the worker is source-agnostic. File sessions in real time play
the sound through `vhr.player.AudioPlayer` (ffmpeg -> sounddevice). It has no clock of its own: the
output callback plays the samples for `FileSource.clock()`, the video time being shown, so pauses,
seeks and slow processing keep A/V sync. `vhr.live.LiveAnalyzer` handles
the irregular timing and `finalize()` writes reports through `pipeline.analyze_signals`.

Camera recording (`vhr.camera.Recorder`, desktop only): **● Record** runs a record-only session
(`SessionSpec.analyse=False`, `LiveWorker._run_record_only`: no face model, no report). **Save
recording** records during analysis. `config.REC_QUALITY` holds the ffmpeg presets (in `config` so
the UI can list them without importing cv2): *Near-lossless* (default)
is intra-only (`-g 1`) because inter-frame skip blocks erase the pulse, the YouTube problem. Camera
frames are written by capture time (`write(img, t)`, `frames_to_write`): gaps repeat the last frame
and early frames are dropped, so the video timeline is wall-clock and the microphone WAV (same
`perf_counter` clock) muxes in sync via `audio.mux_audio(offset = mic.t_first - rec.t0)`.
`LiveWorker._finish_recording` always muxes and writes `recording.json`, whether or not a report
follows. File export (`annotated.mp4`) uses the same Recorder untimed, at *Compact*.

`vhr/magnify.py` is independent of the HR pipeline. It reuses the shared helpers (`video.iter_frames`,
`video.FFmpegWriter`, `config.safe_name`) and, for `--face-mask` / `--stabilize` / `auto_band`,
`face.FaceTracker` + `face.skin_mask` (tracking runs once per clip). `magnify()` is the pure
frames-in/frames-out dispatcher; `run_magnify()` adds I/O and returns a `MagnifyResult`. Unlike the
pipeline, it loads the whole clip into memory. The Eulerian methods
deliberately mirror the authors' MATLAB code (EVM_Matlab 1.1) step by step: YIQ, binomial pyramids,
per-level λ_c attenuation, chromatic attenuation, and `drop_last=10`. This keeps
`scripts/evm_reproduce.py` matching the published results, so don't "simplify" those details away.
Presets in `PRESETS` carry the reference parameters.

## Data locations (all gitignored)

- `models/`: downloaded ONNX/MediaPipe models
- `data/downloads/`: yt-dlp cache keyed by video id (max 720p)
- `data/evm_ref/`: MIT EVM reference videos
- `output/`: run results

`vidmagSIGGRAPH2012/` holds the original paper's demo media and is used only for reference.
