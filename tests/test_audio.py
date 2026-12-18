import shutil
import wave

import numpy as np
import pytest

from vhr import audio
from vhr.video import probe

SR = audio.SR


def tone_with_gaps(f0=150.0, seconds=6.0, on_s=1.0, off_s=1.0, seed=0):
    """Voiced 'speech' (harmonic tone) alternating with near-silence."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in (1, 2, 3)) * 0.2
    on = (t % (on_s + off_s)) < on_s
    return (np.where(on, x, 0.0) + 1e-4 * rng.standard_normal(len(t))).astype(np.float32), on


def test_pitch_and_speech_fraction():
    x, on = tone_with_gaps()
    vf = audio.voice_frames(x, 0.0)
    st = audio.summarize(vf, 0.0, 6.0)
    assert abs(st["f0_hz"] - 150) < 5
    assert abs(st["speech_frac"] - on.mean()) < 0.08
    assert np.isnan(audio.summarize(vf, 10.0, 12.0)["f0_hz"])


def test_low_and_high_voices():
    for f0 in (90.0, 260.0):
        x, _ = tone_with_gaps(f0=f0)
        st = audio.summarize(audio.voice_frames(x, 0.0), 0.0, 6.0)
        assert abs(st["f0_hz"] - f0) / f0 < 0.05


def test_silence_is_not_speech():
    x = (1e-4 * np.random.default_rng(1).standard_normal(3 * SR)).astype(np.float32)
    st = audio.summarize(audio.voice_frames(x, 0.0), 0.0, 3.0)
    assert st["speech_frac"] == 0.0 and np.isnan(st["f0_hz"])


def test_buffer_window_timing_and_offset():
    buf = audio.AudioBuffer(cap_s=1)
    block = np.arange(SR // 10, dtype=np.int16)
    for i in range(30):  # 3 s of contiguous 100 ms blocks with timestamp jitter
        buf.add(100.0 + 0.1 * i + 0.003 * (-1) ** i, block)
    assert abs(buf.duration - 3.0) < 1e-6
    buf.offset = 100.0  # analysis axis = buffer clock - 100
    x, t0 = buf.window(1.0, 2.0)
    assert abs(t0 - 1.0) < 5e-3 and abs(len(x) - SR) <= 1  # first block's 3 ms jitter
    # a 1 s gap is kept as silence
    buf.add(104.0, block)
    assert abs(buf.duration - 4.1) < 5e-3
    assert len(buf.window(10.0, 11.0)[0]) == 0


def test_speaking_correlation_attributes_speech():
    fs = 30.0
    rng = np.random.default_rng(0)
    n = int(5 * fs)
    tt = np.arange(n) / fs
    # 4 syllables/s in 1 s bursts separated by 0.7 s pauses
    syll = ((np.sin(2 * np.pi * 4.0 * tt) > 0) & ((tt % 1.7) < 1.0)).astype(float)
    loud = -60 + 30 * np.convolve(syll, np.ones(3) / 3, "same") + rng.normal(0, 1, n)
    jaw = 0.3 * syll + rng.normal(0, 0.02, n)  # jaw opens with each syllable
    r_own = audio.speaking_correlation(jaw, loud, fs)
    r_other = np.median([audio.speaking_correlation(rng.permutation(jaw), loud, fs)
                         for _ in range(20)])
    assert r_own > audio.R_SPEAK > r_other
    assert np.isnan(audio.speaking_correlation(jaw[:10], loud[:10], fs))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
@pytest.mark.parametrize("offset", [-0.5, 0.0, 0.5])
def test_mux_audio_aligns_by_offset(tmp_path, offset):
    """A beep 1.5 s into the WAV lands at 1.5 + offset s in the muxed video."""
    from vhr.camera import Recorder
    video = tmp_path / "v.mp4"
    rec = Recorder(video, 64, 48, 30.0, quality="Near-lossless")
    for _ in range(120):  # 4 s
        rec.write(np.full((48, 64, 3), 128, np.uint8), block=True)
    rec.close()
    x = np.zeros(5 * audio.SR, np.int16)
    k = int(1.5 * audio.SR)
    x[k:k + audio.SR // 10] = (8000 * np.sin(2 * np.pi * 1000 * np.arange(audio.SR // 10)
                                             / audio.SR)).astype(np.int16)
    wav = tmp_path / "m.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(audio.SR)
        w.writeframes(x.tobytes())
    assert audio.mux_audio(video, wav, offset, duration_s=4.0)
    y, t0 = audio.load_file_audio(video, 0.0, 5.0).window(0.0, 5.0)
    onset = t0 + np.argmax(np.abs(y) > 2000 / 32768) / audio.SR
    assert onset == pytest.approx(1.5 + offset, abs=0.03)
    assert probe(video).frame_count == 120  # all video frames kept


def test_import_is_light():
    """The live app lists microphones on the GUI thread at startup: importing vhr.audio must
    not pull in scipy.signal (~1.2 s warm, several seconds on a cold start)."""
    import subprocess
    import sys
    from pathlib import Path
    code = "import sys, vhr.audio; print('scipy.signal' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).parents[1], check=True)
    assert out.stdout.strip() == "False"
