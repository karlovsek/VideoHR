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

**Face-hand agreement (desktop app, "Track hands").** With hand tracking on, a fifth factor is
multiplied in before the smoothing (the result is clipped to 100):

```
q_hand = 0.6 + 0.6 * exp(-(|BPM_face - BPM_hand| / 8.6)^2)    # both valid; 1 otherwise
       = x1.20 at 0 BPM apart, x1.03 at 5, x0.75 at 10, x0.60 at 20+
```

(`stress.HAND_Q_MIN`, `HAND_Q_GAIN`, `HAND_AGREE_BPM`; see section 6 for the hand channel.)
Without a hand channel the key does not exist and confidence is bit-identical (tested).

### Limiting factor (why confidence is low)

For every unreliable second `stress.limiting_factor` names the weakest term, compared in the
form it enters the product (`q_face`, `sqrt(q_snr)`, `q_motion^0.25`, `q_agree`):
*No face*, *Weak pulse signal*, *Head motion* or *Regions disagree* (with hand tracking also
*Face and hand disagree*, `q_hand` < 1; when the two agree, `q_hand` > 1 is never the weakest). If the weakest term is SNR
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

## 6. Desktop-app channels: voice, facial expression, breathing, hand pulse

Added to the desktop app only (`live_app.py`, `vhr/live.py`; the web app and `analyze.py` are
unchanged). Motivation: H.264 often removes the pulse colour change (§5, compression), but other
signals survive. Read-only probes on three test clips (Obama 6:00 still with eyes closed, Obama
10:00 talking, Trump 0:30-1:30 press conference):

| Channel | Probe result |
|---|---|
| Voice | Talking clips: speech 54-65 % of the time, F0 found in ~50 % of 10 ms frames (median ~165 Hz, IQR ~38 Hz), ~4 syllable peaks/s. Still clip: -59 dBFS, 1 % speech. |
| Expression | Blendshape p5-p95: Trump browDown 0.05-0.71 (frown), talking clip smile 0-0.29 and browInnerUp 0-0.28, still clip flat. |
| Breathing | 60 s estimates 8 / 16 / 12 per min (chest flow) and 8 / 12 / 12 (head bob), but weak peaks; 20 s chunks jumped 6-21 /min. |

### Voice (`vhr/audio.py`)

Audio: the microphone (webcam sessions, `sounddevice`, stamped with `time.perf_counter` like the
camera frames) or the file's own track (decoded once with ffmpeg). 16 kHz mono, 40 ms windows
every 10 ms:

```
loudness = 20 log10(RMS)                                    dBFS
speech   = loudness > noise floor + 15 dB and > -55 dBFS    floor = 20th percentile, ~34 s context
F0       = SR / argmax normalised autocorrelation, 70-400 Hz, voiced if peak > 0.4 (speech frames)
syllables = peaks of the smoothed loudness envelope (prominence 4 dB, >= 100 ms apart)
```

**Is the tracked face speaking?** The correlation r over 5 s between the jaw-motion energy
(|d jawOpen|, 0.3 s smoothing) and the loudness envelope at video rate. Speaking = speech share > 0.3
and r > **0.25**. With that threshold, 68 % of speech seconds are attributed on the clip where the
on-screen speaker talks throughout, and 32 % on the Trump clip, where a reporter also speaks off-screen.
Calibrated on these two clips only.

**Arousal.** With audio the arousal weights become hr 0.30, rmssd 0.15, jump 0.15, blink 0.15,
motion 0.10, **voice 0.15**, where voice = mean of the robust z of F0 (semitones, floor 1 st) and
loudness (floor 3 dB) over the seconds where the tracked face speaks (0 elsewhere). The baseline is
all of the subject's own speech. Without audio the original weights (§5) apply unchanged. Pitch and
loudness also rise with emphasis, room size and microphone distance: soft evidence, like RMSSD.

### Facial expression (`face.expression_vector`)

Left/right means of the MediaPipe blendshapes: smile (mouthSmile), frown (browDown), brow raise
(browInnerUp), lip press (mouthPress), jaw open, squint, gaze away (max eyeLook*). Per second, the
strongest of smile / frown / brow raise (>= 0.3), lip press (>= 0.4) and gaze away (>= 0.5) is named,
otherwise "neutral"; "eyes closed" if the mean blink score is > 0.6. Squint has a high resting
level (0.3-0.6) and jaw open is speech, so neither is named. **These are descriptive facial
movements, not emotions**, and they do not enter the arousal score (§4 applies: a frown is not
evidence of deception).

### Breathing (`vhr/resp.py`, experimental)

Two sources per frame: the median vertical optical flow (Farneback) in a region below the face
(face box +- 0.6 face widths, chin + 0.3 .. 1.3 widths, resized to 128 px wide), and the vertical
nose position. Per 30 s window both are taken as **velocities** (the flow as measured, the nose
position differentiated), band-passed to 0.1-0.6 Hz, and the periodogram peak (8x zero padding) is
found. A peak within 0.025 Hz of a band edge is rejected as spectral slope, so the usable range is
~7.5-34.5 /min.

```
share   = power within +-0.025 Hz of the peak / band power
q_i     = clip((share_i - 0.42) / (0.70 - 0.42), 0, 1)
agree   (|rate_chest - rate_head| <= 3 /min):  q = 0.6 max(q) + 0.4 min(q) + 0.2, rate = share-weighted mean
disagree: q = 0.6 max(q);  one source only: q = 0.7 q
conf    = 100 q (1 - 0.6 speech_share)           reliable if conf >= 40
```

**Null calibration.** A 30 s window holds only ~15 frequency bins in the band, so noise often looks
peaky. Noise-only windows give share 0.27 (median) and 0.45 (97th percentile), and a breathing
sine at SNR 1 gives ~0.63. A first version that analysed integrated displacement passed 18-70 %
of noise windows as reliable (a random walk piles power at the low band edge). With velocities,
edge rejection and agreement it is <= 0.3 % for white, random-walk and AR(0.95) noise
(`tests/test_resp.py`).

**Result on YouTube clips:** 0 % reliable seconds on all three test clips, including the
meditation clip. There the chest and head peak shares were 0.22-0.47 (noise level) and the rate
jumped 8-30 /min between windows: H.264 removes the subtle motion as it removes the pulse colour.
No contact reference was available, so the rate is labelled *experimental, unvalidated*; webcam use
with the shoulders in view is untested so far.

**Cost.** In file mode, the processing time rises by ~17 % (chest flow ~0.9 ms per frame, voice
and breathing ~10 ms per second).

### Hand heart rate (`vhr/hands.py`, "Track hands", off by default)

**Idea.** The hand's skin pulses with the same heart as the face, so it is a second, independent
measurement. Two separate skin sites agreeing within +-5 BPM by chance is unlikely. This is the
same null argument as for `q_agree` (noise-only ROIs agree within 6 BPM only ~3 % of the time), but
the hand sites are farther apart and do not share the face's shadows, speech motion or hair. So
agreement raises confidence (x1.2) and clear disagreement lowers it (x0.75 at 10 BPM, x0.6 at 20+;
formula in section 5). The reported heart rate stays the face estimate: the hand only votes.

**Tracking.** MediaPipe HandLandmarker (VIDEO mode, `num_hands=2`) runs on the analysis frame
downscaled to 480 px wide. The skin colour is averaged at the analysis resolution on every frame.
The hand is tracked independently of the face, also in frames without one. Of up to two hands the
subject hand is the one with the most usable skin x 1/(1 + motion), with hysteresis: another hand
must score 1.5x higher for 6 frames. A hand whose box lies more than 30 % inside the face box is
ignored (it also corrupts the face ROIs); if it is the only hand, the app says "Hand covers the
face".

**ROIs.** The palm polygon (landmarks 0, 1, 5, 9, 13, 17) is shrunk 25 % towards its centroid. The
five distal finger segments (tip to the joint below) are quads with a half-width of 0.07 hand sizes
(|lm0 - lm9|), because fingertips are rich in capillaries. Pixels with V < 40, S > 200 or any
channel >= 250 are dropped. An ROI is unusable with fewer than 12 px or under 30 % of its area left.
The hand HR uses the same `rppg.extract_pulse` / `window_estimate` (live) and `estimate_hr` (report)
with SNR-weighted fusion over the six ROIs, and the same 10 s window and causal smoothing as the face.

**Gating.** A noisy hand must not penalise a good face, so `q_hand` applies only to seconds where the
hand is valid. That needs all of the following:
- at least 70 % of the window has a usable ROI;
- the mean hand motion over the 10 s window is below 0.5 hand sizes/s;
- the fused hand SNR is at least -4 dB (the noise floor is about -7.5 dB);
- the hand does not cover the face.

Motion is the median landmark speed. The first version gated on the last 3 s only. It let through
seconds whose 10 s spectral window still held the movement (and a switch between hands): at
29-31 s the hand read ~50 BPM against a face at 78. Gating on the whole window, as `q_motion` does
for the face, removed most of that.

**Palm or back.** The sign of (lm5 - lm0) x (lm17 - lm0) in image coordinates, flipped for the left
hand, tells palm from back; it is "edge-on" when |cross| / size^2 < 0.15. MediaPipe labels
handedness as if the image were mirrored, so the code takes the opposite label for our unmirrored
frames. The result does not depend on that convention or on a camera that mirrors in its driver:
mirroring flips both the label and the sign. On the reference recording, where the palms faced the
camera throughout, 99 % of hand frames were classified as palm. No back-of-hand footage has been
recorded yet, so "the palm gives the stronger signal" is literature-based (glabrous skin, dense
capillary loops) and not measured here.

**Reference check** (`recording_20261217-162859`: 50 s, 1280x720, near-lossless webcam, file mode):

| Phase | Hand valid | Median abs(face - hand) |
|---|---|---|
| 0-12 s, one palm still | 12 / 12 s | 1.8 BPM (face reliable in all 12 s) |
| 12-29 s, hands moving | 0 s | - |
| 29-41 s, both palms up, mostly still | 4 s | 27 BPM at 30 s (face unreliable there), 15 at 37 s (hand estimate still climbing after the low stretch), then 3.5 and 0.2 |
| 42-50 s, hands hidden | 0 s | - |

Overall, 33 % of seconds had a valid hand, with a median delta of 2.5 BPM; 88 % of those seconds were
within 5 BPM. Hand motion (10 s means) was 0.15-0.3 hand sizes/s while still and 0.7-1.2 while moving,
which set the 0.5 threshold. In the two-hand phase the hand SNR stayed low (-4 to -5 dB) although
the hands were still. With one 50 s recording these thresholds are a first calibration; they should
be checked on more footage, ideally with a contact pulse reference.

**Cost.** In file mode (as fast as possible, 720p) processing fell from 68 to 38 fps (and from 59 to
33 fps in a second run on a busier machine), about -45 %, with the model on every 2nd frame
(`HAND_EVERY = 2`; landmarks are reused in between, ROI colour is still measured on every frame).
On every frame it was 27 fps (-60 %). Most of the cost is MediaPipe's palm detector: with
`num_hands=2` it runs on every model frame while fewer than two hands are tracked. `num_hands=1`
halves the model time (12.6 vs 23.4 ms/frame) but gives up choosing the steadier hand. Real-time
webcam analysis at 30 fps still keeps up.

**Future work.** Pulse transit time: the pulse wave reaches the hand later than the face, so the
phase lag between the two pulse waveforms relates to arterial stiffness and blood pressure. That
needs a frame-accurate common clock and higher SNR than a webcam gives; it is not attempted here.

## References

- W. Wang, A. C. den Brinker, S. Stuijk, G. de Haan, "Algorithmic Principles of Remote PPG," IEEE TBME, 2017.
- G. de Haan, V. Jeanne, "Robust Pulse Rate From Chrominance-Based rPPG," IEEE TBME, 2013.
- W. Verkruysse, L. Svaasand, J. Nelson, "Remote plethysmographic imaging using ambient light," Opt. Express, 2008.
- X. Liu et al., "Multi-Task Temporal Shift Attention Networks for On-Device Contactless Vitals Measurement," NeurIPS 2020.
- G. Boccignone et al., "pyVHR: a Python framework for remote photoplethysmography," PeerJ CS, 2022.
- X. Liu et al., "rPPG-Toolbox: Deep Remote PPG Toolbox," NeurIPS Datasets & Benchmarks, 2023.
- National Research Council, *The Polygraph and Lie Detection*, National Academies Press, 2003.
- C. F. Bond, B. M. DePaulo, "Accuracy of deception judgments," Personality and Social Psychology Review, 2006.
