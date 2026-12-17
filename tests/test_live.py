import numpy as np
import pytest

from vhr import live
from vhr.face import ROI_NAMES, FrameMeasure

R = len(ROI_NAMES)
BASE = np.array([180.0, 130.0, 110.0])
SIGNATURE = np.array([0.33, 0.77, 0.53])  # relative pulsatile strength R, G, B


def jittered_times(seconds, fps=30.0, jitter=0.2, drop=0.05, seed=0):
    """Capture times at ~fps with +-jitter (fraction of a frame) and randomly dropped frames,
    plus one 0.5 s dropout (USB hiccup) in the middle."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fps)
    t = np.arange(n) / fps + rng.uniform(-jitter, jitter, n) / fps
    keep = rng.random(n) > drop
    mid = seconds / 2
    keep &= ~((t > mid) & (t < mid + 0.5))
    return np.sort(t[keep])


def measure(t, bpm, rng, noise=0.002, pulse_amp=0.003):
    phase = 2 * np.pi * bpm / 60 * t
    pulse = np.sin(phase) + 0.3 * np.sin(2 * phase)
    rgb = BASE * (1 + pulse_amp * pulse * SIGNATURE)
    rgb = np.tile(rgb, (R, 1)) * (1 + noise * rng.standard_normal((R, 3)))
    return FrameMeasure(rgb=rgb, bbox=np.array([0.3, 0.2, 0.7, 0.8]), polys=np.zeros((26, 2)),
                        blink=0.05, pose=np.array([0.0, 0.0, 1.0, 2.0, 0.5]))


def run_stream(times, bpm, pulse_amp=0.003, seed=1):
    rng = np.random.default_rng(seed)
    an = live.LiveAnalyzer("pos", calibration_s=20)
    states, next_tick = [], 0.0
    for t in times:
        an.add(float(t), measure(t, bpm, rng, pulse_amp=pulse_amp))
        if t >= next_tick:
            st = an.tick()
            if st is not None:
                states.append(st)
            next_tick = t + 1.0
    return an, states


@pytest.mark.parametrize("bpm", [55.0, 72.0, 110.0])
def test_recovers_hr_with_jitter_and_drops(bpm):
    an, states = run_stream(jittered_times(40), bpm)
    settled = [s for s in states if s.t > 15]
    assert settled
    est = np.array([s.bpm for s in settled])
    assert np.nanmedian(np.abs(est - bpm)) <= 3.0
    assert np.mean([s.confidence for s in settled]) >= 40


def test_noise_only_is_rarely_reliable():
    _, states = run_stream(jittered_times(60, seed=3), 70.0, pulse_amp=0.0, seed=4)
    conf = np.array([s.confidence for s in states])
    assert np.mean(conf >= 40) < 0.15


def test_calibration_then_arousal():
    an, states = run_stream(jittered_times(50), 72.0)
    assert states[0].label in ("Calibrating", "Unreliable") and np.isnan(states[0].arousal)
    assert states[-1].calibration == 1.0
    assert np.isfinite(states[-1].arousal) and states[-1].label != "Calibrating"


def test_low_fps_flagged():
    _, states = run_stream(jittered_times(20, fps=10.0), 72.0)
    assert states and all(s.low_fps for s in states)


def test_resample_marks_gaps_missing():
    ts = np.array([0.0, 0.1, 0.2, 1.0, 1.1])
    x = np.arange(5, dtype=float)[:, None]
    grid = np.array([0.05, 0.5, 1.05])
    out = live.resample(ts, x, grid, max_gap=0.25)[:, 0]
    assert out[0] == pytest.approx(0.5) and np.isnan(out[1]) and out[2] == pytest.approx(3.5)


def test_finalize_writes_reports(tmp_path):
    an, _ = run_stream(jittered_times(30), 72.0)
    summary, md, files = an.finalize(tmp_path)
    assert all(p.exists() for p in files.values())
    assert abs(summary["bpm_mean"] - 72) <= 3
    header = files["csv"].read_text(encoding="utf-8").splitlines()[0]
    assert "bpm_live" in header and "arousal_live" in header


def test_voice_and_expression_channels(tmp_path):
    from vhr import audio
    from vhr.face import EXPR_NAMES
    times = jittered_times(40)
    rng = np.random.default_rng(2)
    t_audio = np.arange(int(41 * audio.SR)) / audio.SR
    speak = (t_audio % 2) < 1.2  # talking in bursts
    x = np.where(speak, 0.2 * np.sin(2 * np.pi * 160 * t_audio), 0) + 1e-4 * rng.standard_normal(len(t_audio))
    buf = audio.AudioBuffer.from_array((x * 32767).astype(np.int16), 0.0)
    an = live.LiveAnalyzer("pos", calibration_s=20)
    an.audio = buf
    smile = EXPR_NAMES.index("smile")
    jaw = EXPR_NAMES.index("jaw_open")
    states, next_tick = [], 0.0
    for t in times:
        m = measure(t, 72.0, rng)
        m.expr = np.zeros(len(EXPR_NAMES))
        m.expr[smile] = 0.6
        m.expr[jaw] = 0.4 if (t % 2) < 1.2 and (t * 8) % 1 < 0.5 else 0.0  # jaw moves with speech
        an.add(float(t), m)
        if t >= next_tick:
            st = an.tick()
            if st is not None:
                states.append(st)
            next_tick = t + 1.0
    last = states[-1]
    assert last.expression == "smile"
    assert abs(last.f0_hz - 160) < 8 and 0.3 < last.speech_frac < 0.9
    assert last.voice.startswith(("speaking", "other speaker"))
    summary, md, files = an.finalize(tmp_path)
    header = files["csv"].read_text(encoding="utf-8").splitlines()[0]
    for col in ("expr_smile", "speech_frac", "f0_hz", "resp_rate", "voice", "expression"):
        assert col in header
    assert summary["voice"]["speech_pct"] > 20 and "Voice" in md
    assert summary["expression_pct"]["smile"] > 90
