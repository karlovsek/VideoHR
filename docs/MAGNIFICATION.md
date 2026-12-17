# Video magnification - research notes and reproduction of MIT EVM (SIGGRAPH 2012)

Goal: reproduce the MIT "Eulerian Video Magnification" results (pulse colour in `face`,
wrist pulse in `wrist`, the Batman film clip `batman3_result.avi` from the SIGGRAPH 2012
presentation) and add the best method that runs well on a CPU laptop.

## 1. What the reference videos are

The files named in the request are inside the authors' presentation archive
`vidmagSIGGRAPH2012.zip` (https://people.csail.mit.edu/mrub/evm/):

| File | Content | Method | How to recreate here |
|---|---|---|---|
| `face.wmv` | source + result side by side (1072x608, 60 fps) | colour EVM, 50-60 BPM band, alpha 50 | `--preset face --side-by-side` on `face.mp4` |
| `wrist.wmv` | source + result side by side (1288x368) | linear motion EVM, IIR filter, alpha 10 | `--preset wrist --side-by-side` (or `wrist-riesz`) |
| `batman3_result.avi` | result only: pulse colour on a feature-film scene | colour EVM | the film source is copyrighted and not distributed; use `--preset pulse-auto --stabilize` on your own clip |

The authors' MATLAB code (`EVM_Matlab-1.1`, `reproduceResults.m`) gives the exact parameters,
which are encoded in the presets of `vhr/magnify.py`.

## 2. State of the art (2012 -> 2024)

| Year | Method | Idea | Strengths | Weaknesses | CPU |
|---|---|---|---|---|---|
| 2012 | **Linear EVM** (Wu et al., SIGGRAPH) | spatial pyramid + temporal band-pass, add amplified intensity change | simple, colour *and* motion, very fast | noise is amplified as well; limit (1+alpha)·delta < lambda/8; clipping and halos | real-time |
| 2013 | **Phase-based** (Wadhwa et al., SIGGRAPH) | complex steerable pyramid; amplify local *phase* (= motion) | much larger amplification, noise is shifted instead of amplified | over-complete pyramid (8 orientations) is slow and memory-hungry | slow |
| 2014 | **Riesz pyramid** (Wadhwa et al., ICCP) | Riesz transform on a Laplacian-like pyramid gives the same quaternionic phase cheaply | phase-based quality at a fraction of the cost (authors: ~4x faster) | approximation errors at some wavelengths | real-time capable |
| 2017-18 | Acceleration / jerk-aware magnification (Zhang et al. CVPR 2017; Takeda et al. CVPR 2018) | magnify only deviations from smooth/large motion | works with moving objects | specialised | medium |
| 2018 | **Learning-based VMM** (Oh et al., ECCV) | CNN encoder - manipulator - decoder trained on synthetic data | fewer artefacts, robust to noise, linear behaviour | needs PyTorch/TensorFlow; trained for motion, not colour | slow without GPU |
| 2023 | STB-VMM (Lado-Roige & Perez) | Swin-transformer backbone | sharper output than Oh et al. | heavy | GPU |
| 2023-24 | EulerMormer; FD4MM (CVPR 2024); axial VMM | transformers, frequency decoupling, direction-selective magnification | current benchmark leaders | GPU-oriented, research code | GPU |
| 2024 | FAST-MM | lighter learning-based model (4.2x fewer FLOPs, 2.7x faster than prior art) | towards real-time | still a neural net | GPU preferred |

**Colour (pulse) magnification** is still done with Eulerian colour EVM: the learning-based
methods target motion. Their gain comes from better handling of noise and large motions,
neither of which helps the (sub-percent) colour pulse signal.

### Choice for this app

- **Colour:** Eulerian colour EVM, ported exactly from the authors' MATLAB, plus two
  extensions for real-world footage: **face-stabilised magnification** and **automatic
  band selection from the rPPG heart rate** (section 4).
- **Motion:** exact port of linear EVM (IIR and Butterworth variants) for faithful reproduction,
  and the **phase-based Riesz pyramid** as the best CPU-friendly method. Learning-based models
  (Oh et al. 2018 and successors) are a possible future plug-in (they need PyTorch and are slow
  without a GPU).

## 3. Reproduction of the published results

`python scripts/evm_reproduce.py` downloads the authors' source and result videos, runs our
implementation with the reference parameters and compares the **magnification signal**
(output - source) with the authors' result. Metric: per-pixel temporal correlation and
amplitude ratio on the 20 % of pixels that the reference changes most (after a light spatial
blur, because the published MP4 sources are re-encodes whose compression noise differs from
the originals). 1.00 / 1.00 = identical.

| Case | Method | Correlation | Amplitude ratio |
|---|---|---|---|
| face | colour, ideal 0.83-1 Hz, alpha 50, level 4 | **0.99** | **1.00** |
| face2-color | colour, level 6 | 0.97 | 1.08 |
| face2-motion | linear, Butterworth 0.5-10 Hz, alpha 20, lambda_c 80 | **1.00** | 1.07 |
| wrist | linear, IIR r1=0.4 r2=0.05, alpha 10, lambda_c 16 | 0.94 | 0.95 |
| baby | linear, IIR, alpha 10 | 0.87 | 0.96 |
| baby2 | colour, 2.33-2.67 Hz, alpha 150 | 0.91 | 1.01 |

Details that had to match the reference to get there:

- processing in YIQ ("NTSC") colour space, MATLAB `ntsc2rgb` clipping (scale pixels > 1);
- binomial-5 pyramids (`cv2.pyrDown/pyrUp` use the same kernel and reflect-101 borders);
- `buildLpyr('auto')` height, and the per-level gain rule with the "representative wavelength"
  that starts at diag/3 for the coarsest level and an exaggeration factor of 2;
- the ideal band-pass keeps **positive frequencies only** (so the effective gain is ~alpha/2);
- the reference processes `len - 10` frames, which changes the FFT bins of the ideal filter
  (291 frames select one bin in 0.83-1 Hz, 301 frames two) - before matching this, `face`
  reached only 0.44 correlation;
- `butter(1, fc/fs)` normalises by fs instead of fs/2, so effective cut-offs are half the
  nominal ones; reproduced on purpose.

### Linear EVM vs phase-based Riesz on `wrist`

Measured with optical flow in the wrist region (band 0.8-2 Hz) and frame-to-frame noise on the
static table and the dark background, relative to the source video (first 10 s):

| Method | Pulse motion gain | Noise gain (table) | Noise gain (dark background) |
|---|---|---|---|
| Linear EVM (MIT parameters) | 3.3x | 2.2x | 3.9x |
| Riesz, alpha 10 | 4.8x | 1.2x | 0.75x |
| Riesz, alpha 30, no noise floor | 11.8x | 1.9x | 1.7x |
| **Riesz, alpha 30 + noise floor (default)** | **10.5x** | **1.5x** | **1.1x** |

Phase-based magnification moves structures instead of adding intensity, so it reaches ~3x the
motion of the published linear result with less added noise. The *noise floor* option (ours)
fades phase amplification where the local Riesz amplitude is near the level's noise floor
(flat or dark areas, where phase is meaningless).

Synthetic check (`tests/test_magnify.py`): sub-pixel sinusoidal translation of stripes with
wavelengths 6-32 px is magnified 7.6-10.5x at alpha = 10 (theory ~11 x band-pass response).

## 4. Pulse colour on real-world footage (the "Batman" case)

Plain colour EVM assumes a static camera and subject: every change in the frequency band is
amplified. On a 15 s YouTube talking-head clip this produced strong colour blobs on the moving
lips/eyes and on the animated background (`youtube_pulse_color_sbs.mp4`). Three additions fix
most of it (`--preset pulse-auto --stabilize`):

1. **Skin mask** (`--face-mask`): magnify only facial skin - face oval minus eyes, eyebrows and
   lips, feathered edges - using the app's face tracker.
2. **Face stabilisation** (`--stabilize`): each frame is aligned to the median face pose with a
   similarity transform from rigid landmarks (eye corners, nose bridge, forehead, temples);
   EVM runs on the aligned face crops, and the amplified colour change is warped back. A skin
   pixel then stays the same skin pixel over time.
3. **Automatic band** (`pulse-auto`): the heart rate is estimated with POS on the mean skin
   colour, and the band is set to HR +- 0.1 Hz. MIT did the same manually (50-60 BPM for
   `face`); a generic 0.8-2 Hz band also contains speech and head-motion rhythms.

Remaining limits: 3-D head rotation changes shading in ways a 2-D similarity cannot remove,
large expressions still leak through, and a moving camera breaks the method.

## 5. Practical notes

- Colour EVM and Riesz hold the clip in memory (float32 RGB): ~1.1 MB per 640x360 frame,
  ~11 MB per 1280x720 frame. Use `--max-width 640` and clips of up to ~30 s.
- Measured speed on the Core Ultra 7 155H at 640x352 (processing only): colour EVM ~28 fps,
  linear EVM ~19 fps, Riesz ~15 fps. End to end with decoding and H.264 encoding, the 894-frame
  `wrist` side-by-side took 100 s with Riesz; a 15 s stabilised `pulse-auto` clip took ~40 s
  (face tracking included).
- All presets: `python magnify.py --list`.

## References

- H.-Y. Wu, M. Rubinstein, E. Shih, J. Guttag, F. Durand, W. T. Freeman, "Eulerian Video Magnification for Revealing Subtle Changes in the World", SIGGRAPH 2012. https://people.csail.mit.edu/mrub/evm/
- N. Wadhwa, M. Rubinstein, F. Durand, W. T. Freeman, "Phase-Based Video Motion Processing", SIGGRAPH 2013. http://people.csail.mit.edu/nwadhwa/phase-video/
- N. Wadhwa, M. Rubinstein, F. Durand, W. T. Freeman, "Riesz Pyramids for Fast Phase-Based Video Magnification", ICCP 2014. https://people.csail.mit.edu/nwadhwa/riesz-pyramid/RieszPyr.pdf
- Y. Zhang, S. L. Pintea, J. C. van Gemert, "Video Acceleration Magnification", CVPR 2017.
- S. Takeda et al., "Jerk-Aware Video Acceleration Magnification", CVPR 2018.
- T.-H. Oh et al., "Learning-based Video Motion Magnification", ECCV 2018. https://arxiv.org/abs/1804.02684
- R. Lado-Roige, M. A. Perez, "STB-VMM: Swin Transformer Based Video Motion Magnification", 2023. https://arxiv.org/abs/2302.10001
- F. Wang et al., "EulerMormer: Robust Eulerian Motion Magnification via Dynamic Filtering within Transformer", 2023. https://arxiv.org/abs/2312.04152
- F. Wang et al., "Frequency Decoupling for Motion Magnification via Multi-Level Isomorphic Architecture" (FD4MM), CVPR 2024. https://arxiv.org/abs/2403.07347
- "Revisiting Learning-based Video Motion Magnification for Real-time Processing" (FAST-MM), 2024. https://arxiv.org/abs/2403.01898
- "Learning-based Axial Video Motion Magnification", 2023. https://arxiv.org/abs/2312.09551
