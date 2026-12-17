# VideoHR - technical research and design rationale

Target machine: Lenovo ThinkPad, Windows 11, Intel Core Ultra 7 155H (16 cores), Intel Arc iGPU
(no CUDA), 64 GB RAM. Everything therefore had to run well **on the CPU**.

## 1. Video download - `yt-dlp`

| Option | Verdict |
|---|---|
| **yt-dlp** (Python API) | Chosen. Actively maintained, keeps up with YouTube changes, supports format selection and caching. |
| pytube / pafy | Frequently broken by YouTube changes, unmaintained. |

- Format: `bv*[height<=720]+ba / b[height<=720]`, merged into `.mp4`.
- **ffmpeg is required**: YouTube serves video and audio as separate DASH streams above 360p;
  yt-dlp calls ffmpeg to merge them. ffmpeg is also used to encode the annotated output
  (H.264 + original audio). Install: `winget install Gyan.FFmpeg`.
- 720p is plenty: the face typically covers 150-300 px, and rPPG works on spatially averaged colour.
  Higher resolutions only slow decoding.
- Downloads are cached in `data/downloads/<video-id>.mp4`.

## 2. Face detection and ROI - MediaPipe FaceLandmarker

| | MediaPipe FaceLandmarker (Tasks API) | OpenCV Haar cascade | OpenCV DNN (ResNet-SSD / YuNet) |
|---|---|---|---|
| Output | 478 3-D landmarks, 52 blendshapes, head-pose matrix | bounding box | bounding box (+5 points for YuNet) |
| CPU speed @640 px | ~8-15 ms/frame | ~5-10 ms | ~10-25 ms |
| ROI stability | excellent - ROIs follow skin geometry | poor: box jitters, ROI includes hair/background | medium |
| Blink / head pose | free (blendshapes + transformation matrix) | no | no |
| Profile / partial faces | good with tracking | poor | medium |

**Chosen: MediaPipe FaceLandmarker for landmarks.** rPPG quality is dominated by how well the
ROI stays on the same patch of skin; landmark-defined polygons on the **forehead** and **both
cheeks** do that far better than a sub-rectangle of a jittery bounding box. Blink scores
(`eyeBlinkLeft/Right`) and head pose come at no extra cost, satisfying the "additional visual
indicators" requirement without slowing the pipeline.

**Finding during implementation - two-stage detection.** Run on the full frame, FaceLandmarker
found the speaker in only ~50 % of frames of the press-conference test video, and locked onto a
bystander instead. Its built-in detector is BlazeFace *short-range*, which works on a 128x128
version of the whole frame: a face 10 % of the frame wide becomes ~13 px, at the edge of what it
can see. Increasing the analysis resolution did not help (the detector input is fixed). The
final design therefore uses:

1. **OpenCV YuNet** (`cv2.FaceDetectorYN`, 0.2 MB ONNX, built into OpenCV) on the 640 px frame
   every 3rd frame to find *all* faces - 100 % speaker detection on the same footage, ~7 ms.
2. **Subject selection**: score = face area x centrality; the tracked face is kept unless another
   scores 1.25x higher for 12 frames; if the subject is briefly lost (occluded by a microphone,
   detector miss) the frame is reported as "no face" rather than switching to a bystander.
3. **FaceLandmarker in VIDEO mode on a 1.8x face crop** resized to 256 px, so the face always
   fills its input. Landmarks are mapped back to full-resolution coordinates and smoothed with an
   adaptive exponential filter (strong when still, light during movement) so ROI edges do not
   flicker.

Total cost ~14-16 ms/frame. Skin colour is averaged on the **full-resolution** frame (more pixels
per ROI = less quantisation noise); inside each polygon a loose YCrCb skin gate removes eyebrows,
hair, glasses frames and specular highlights before averaging.

## 3. rPPG algorithm

| Method | CPU cost | Motion robustness | Compression robustness | Notes |
|---|---|---|---|---|
| GREEN (Verkruysse 2008) | negligible | poor | poor | baseline |
| ICA / PCA | low | medium | poor | needs long windows, channel ordering ambiguity |
| **CHROM** (de Haan 2013) | negligible | good | medium-good | chrominance projection cancels specular/intensity changes |
| **POS** (Wang 2017) | negligible | **best classical** | medium-good | projection plane orthogonal to skin tone; no prior skin-tone assumption |
| TS-CAN / MTTS-CAN | ~15-40 ms/frame CPU | very good on lab data | **degrades on YouTube compression** | needs TensorFlow, trained on UBFC/PURE (uncompressed) |
| EfficientPhys / PhysNet / PhysFormer | 30-200 ms/frame CPU | very good on lab data | degrades | PyTorch, GPU oriented |

Libraries considered:

- **pyVHR** - complete framework, but pins old numba/torch/cupy versions, GPU-oriented, does not
  install cleanly on Windows + Python 3.11.
- **rPPG-Toolbox** - excellent for research benchmarking of neural models, but a training
  framework (PyTorch, dataset loaders, YAML configs), not a runtime library.
- **Own NumPy/SciPy implementation** - POS, CHROM and GREEN are 10-30 lines each, run in
  milliseconds for a whole clip, and avoid heavy dependencies. **Chosen.**

Neural models are documented as a future plug-in: their published accuracy advantage is
measured on uncompressed lab datasets with stationary subjects. YouTube's H.264/VP9 compression
quantizes exactly the tiny (<1 %) colour variations rPPG relies on and destroys much of the
advantage, while costing 10-100x more CPU.

### Signal chain

1. Per frame, per ROI: mean skin RGB (NaN if the face/ROI is missing; short gaps interpolated).
2. **POS** (default): 1.6 s sliding windows, temporal normalisation, projection onto
   `[0,1,-1]` and `[-2,1,1]`, alpha-tuning, overlap-add. (CHROM analogous.)
3. Butterworth band-pass 0.7-3.5 Hz (42-210 BPM), zero-phase.
4. Every 1 s, a 10 s Hann-windowed, zero-padded periodogram per ROI.
5. **SNR** per ROI (de Haan 2013): power within +/-0.1 Hz of the peak plus +/-0.2 Hz of its first
   harmonic, divided by the remaining in-band power, in dB.
6. **ROI fusion**: normalised spectra are summed with linear-SNR weights; the peak is picked with a
   soft continuity prior around the previous estimate (heart rate cannot teleport).
7. Track smoothing: 5 s median filter + max 12 BPM change per second.
8. **HRV**: systolic peaks on the fused waveform -> inter-beat intervals (IBIs), outlier IBIs
   rejected (outside 0.33-1.5 s or >25 % from local median) -> rolling 30 s RMSSD and SDNN.

## 4. Why lies cannot be reliably detected

1. **No physiological lie signature exists.** Lying does not produce a unique pattern of heart rate,
   skin conductance or blinking. What polygraphs measure is *arousal*. The US National Research
   Council review (*The Polygraph and Lie Detection*, 2003) concluded the scientific basis is weak
   and accuracy in realistic screening is far from what is claimed; polygraph evidence is
   inadmissible in most courts.
2. **Arousal is not specific.** Fear of being disbelieved, anger at an accusation, excitement,
   cognitive load, speaking loudly, caffeine and physical posture all raise heart rate and lower HRV
   exactly like "guilty" stress would (the "Othello error"). Practised liars may show *less* arousal.
3. **Camera rPPG is a weak sensor.** The pulsatile colour change is ~0.1-1 % of pixel intensity.
   On YouTube video it competes with compression artefacts, studio lighting, make-up, auto-exposure,
   head movement, speech, and editing cuts. Even contact ECG would not fix point 1.
4. **No ground truth and no baseline.** Interrogation protocols compare responses to control
   questions under controlled conditions; an arbitrary video has neither.
5. **Micro-expression / "vocal stress" claims** have not survived independent replication either.

Therefore VideoHR reports **physiological arousal relative to the person's own baseline in the
clip**, together with **how much the measurement can be trusted** - and nothing about truthfulness.

## 5. Score design

All scores are computed once per second.

### Confidence (0-100 %)

```
q_snr    = sigmoid(SNR_dB + 3)                  # spectral peak quality
q_face   = fraction of frames with a face in the 10 s window
q_motion = 1 / (1 + motion^2)                   # motion 1.0 ~ 0.5 face-widths/s or 40 deg/s
q_agree  = exp(-(median|BPM_roi - BPM| / 6)^2)  # forehead/cheeks agree?
raw        = 100 * q_face * q_snr^0.5 * q_motion^0.25 * q_agree   # 0 where there is no BPM
Confidence = centred 5 s rolling mean of raw                     # 0 where there is no BPM
```

**Smoothing.** The raw value flickered (e.g. 80 -> 0 -> 80 from one second to the next) because
`q_agree` is steep: one second where a single ROI locks onto a different noise peak is enough to
zero it. A centred 5 s rolling mean (`stress.CONF_SMOOTH_S`) removes these single-second dips.
It also *lowers* the null false-positive rate: on 12 noise-only seeds (240 s each) the share of
seconds >= 40 % fell from 4.7 % (mean; worst seed 8.3 %) to 1.7 % (worst 5.0 %), so no constant
had to be tightened. The price is fewer reliable seconds on real footage where good stretches
are short: Obama 6:00-7:00 47.5 -> 47.5 %, Obama 10:00-11:00 23.7 -> 18.6 %, Trump 0:30-1:30
33.3 -> 26.7 %. Loosening the agreement scale to 7-8 BPM would win back 3-7 points, but pushed
the worst null seed to 7-8 %, so it stays at 6 BPM.

**Calibration.** Absolute SNR values on YouTube footage are much lower than on uncompressed lab
video, so the constants were calibrated against a *null distribution*: noise-only RGB traces
(no pulse) pushed through the identical pipeline give a fused SNR of about -7.5 dB (median) and
the three ROIs agree within 6 BPM only ~3 % of the time. Real faces in the test videos reached
-3 .. +1 dB with ~25 % pairwise agreement. With the constants above about **2 % of noise-only
seconds** cross the 40 % threshold, while roughly half of the seconds of a calm talking-head
segment do. This calibration uses a small amount of footage and should be revisited with more
videos (ideally with a contact pulse reference).

Values below **40 %** are treated as **unreliable**: the BPM is drawn in grey, excluded from the
summary statistics and from jump detection, and the arousal label reads "Unreliable".

### Limiting factor (why confidence is low)

For every unreliable second `stress.limiting_factor` names the weakest term, compared in the
form it enters the product (`q_face`, `sqrt(q_snr)`, `q_motion^0.25`, `q_agree`):
*No face*, *Weak pulse signal*, *Head motion* or *Regions disagree*. If the weakest term is SNR
or agreement and the scene is static (`static_frac > 0.70`), the label becomes
*Static scene (video compression)*. Reliable seconds read *OK*.

`static_frac` is the 10 s window mean of the per-frame share of skin-ROI pixels (forehead and
cheek polygons, green channel, full resolution, fixed positions) that are bit-identical to the
previous frame (`video.identical_fraction`). It is only computed for video files; camera frames
are not inter-frame compressed. Measured 10 s values: Obama 6:00-7:00 (still, eyes closed)
0.76-0.86; Obama 10:00-11:00 (talking) 0.34-0.63; Trump 0:30-1:30 0.42-0.64. The threshold
0.70 sits between them; the margin rests on three clips only. The face *box* separated the cases
worse (median 0.63 vs 0.24 / 0.53), because eyes, hair and the box edges keep being refreshed.

The summary reports the share of unreliable seconds per reason and a one-line hint for the
dominant one; the overlay shows the reason under the arousal bar.

### Arousal (0-100, 50 = subject's baseline)

Robust z-scores against the median of the reliable seconds of the same clip
(scale = max(1.4826 * MAD, floor) so a very stable baseline does not explode small changes):

| Component | Direction | Weight | Floor |
|---|---|---|---|
| Heart rate | higher = more aroused | 0.35 | 5 BPM |
| RMSSD (log) | lower = more aroused (vagal withdrawal) | 0.20 | 0.2 |
| abs(BPM(t) - BPM(t-5 s)) | larger jump = more aroused (only positive) | 0.20 | 3 BPM |
| Blink rate (30 s rolling) | higher = more aroused | 0.15 | 3 /min |
| Head-motion energy | more fidgeting = more aroused (only positive) | 0.10 | 0.1 |

```
z      = sum(w_i * clip(z_i, -3, 3))
raw    = 100 * sigmoid(1.2 * z)       # 5 s rolling mean
score  = 50 + (raw - 50) * Confidence/100   # shrink toward "unknown" when unreliable
label  = Calm (<55) | Elevated (55-70) | High (>=70) | Unreliable (conf < 40)
```

Because the baseline is the clip itself, the score answers "is this moment more activated than
this person usually is in this clip?" - it is not comparable across people or videos.

### Known limitations

- Single face: the tracker follows one face; cuts between speakers corrupt the signal (confidence
  drops via ROI disagreement and missing-face penalties, but not always).
- Heavy compression, beauty filters and make-up flatten the pulse.
- **Compression in static scenes.** In a still shot H.264 sends "skip" blocks that repeat the
  previous frame exactly, and the sub-grey-level pulse colour change is not transmitted. On
  Obama 6:00-7:00 (720p, 1.36 Mbps, face 219 px wide, found in 100 % of frames, almost no head
  motion, eyes closed throughout, no speech) the face pixels change by ~0.9 grey levels per frame
  (~5 in the talking segment at 10:00), and a median 92 % of forehead pixels are bit-identical to
  the previous frame (66-68 % in the talking segment and the Trump clip). The 60 s pulse
  spectrum is flat (top peak 3 % of band power), forehead/cheek coherence is ~0.10, and the ROIs
  follow different noise peaks (only 9-17 % of the disagreements are 2x harmonics). Averaging the
  whole skin mask (-2.6 dB) and dropping skip-repeated frames did not help: the information is
  not in the file, so low confidence is the correct result. A live camera does not have this
  problem: its frames are uncompressed or intra-coded, so a still face is an *advantage* there.
  Camera advice: lock auto-exposure and white balance where possible, steady even light, and
  avoid strong MJPEG compression at high resolutions.
- Speech and laughter move the cheeks and modulate light on the skin.
- HRV from rPPG on 30 fps compressed video has ~33 ms timing quantisation and frequent missed
  beats; treat RMSSD as soft evidence only (it is only used where confidence >= 40 %). Observed
  RMSSD values (140-200 ms) are far above typical resting values (20-80 ms), which shows the
  beat-to-beat timing is dominated by noise - its weight in the arousal score is therefore modest.
- Blink detection uses thresholds relative to the subject's resting eyeBlink score (on = max(0.5,
  median + 0.25), off = max(0.3, median + 0.1), closures within 0.3 s merged). It is plausible for
  frontal, well-lit faces (~36 /min for an animated speaker) but under-counts on small or
  squinting faces (~2 /min on the press-conference clip).
- The last 5 s of a clip reuse the final full 10 s window, so the BPM there is flat.
- No validation against contact ground truth was possible on the provided videos.

## References

- W. Wang, A. C. den Brinker, S. Stuijk, G. de Haan, "Algorithmic Principles of Remote PPG," IEEE TBME, 2017.
- G. de Haan, V. Jeanne, "Robust Pulse Rate From Chrominance-Based rPPG," IEEE TBME, 2013.
- W. Verkruysse, L. Svaasand, J. Nelson, "Remote plethysmographic imaging using ambient light," Opt. Express, 2008.
- X. Liu et al., "Multi-Task Temporal Shift Attention Networks for On-Device Contactless Vitals Measurement," NeurIPS 2020.
- G. Boccignone et al., "pyVHR: a Python framework for remote photoplethysmography," PeerJ CS, 2022.
- X. Liu et al., "rPPG-Toolbox: Deep Remote PPG Toolbox," NeurIPS Datasets & Benchmarks, 2023.
- National Research Council, *The Polygraph and Lie Detection*, National Academies Press, 2003.
- C. F. Bond, B. M. DePaulo, "Accuracy of deception judgments," Personality and Social Psychology Review, 2006.
