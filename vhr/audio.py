"""Voice features for the desktop app: loudness, speech activity, pitch (F0), syllable rate,
and whether the tracked face is the one speaking.

Audio comes from a saved video's own track (`load_file_audio`) or from a microphone
(`Microphone`, webcam sessions). Both end up in an `AudioBuffer` on the same time axis as the
video frames. Compressed audio (AAC) keeps prosody far better than H.264 keeps the pulse
colour change, so these channels still work where rPPG fails (docs/RESEARCH.md).

Voice is a *descriptive* channel: pitch and loudness rise with vocal effort and activation,
but also with talking to a room, emphasis or a cold. It is not a lie detector.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# scipy.signal is imported where it is used, not here: the live app lists microphones on the
# GUI thread at startup, and scipy.signal costs ~1.2 s to import (seconds more on a cold start).

SR = 16000  # analysis sample rate (Hz)
HOP = 160  # 10 ms frames
WIN = 640  # 40 ms analysis window
FRAME_HZ = SR / HOP
F0_MIN, F0_MAX = 70.0, 400.0
VOICED_AC = 0.4  # normalised autocorrelation peak needed to call a frame voiced
SPEECH_DB = 15.0  # speech = louder than the noise floor by this much
NOISE_PCT = 20  # noise floor = this percentile of frame loudness over the context
MIN_SPEECH_DBFS = -55.0  # never call quieter frames speech (digital silence, hiss)
R_SPEAK = 0.25  # jaw-motion vs loudness correlation that attributes speech to the face
SPEAK_FRAC = 0.3  # share of speech frames needed before attribution is attempted


class AudioBuffer:
    """Mono int16 audio at SR on a time axis (s). Thread-safe: a microphone callback appends
    while the analysis thread reads windows.

    Times passed to `add` are on the buffer's own clock; `offset` is subtracted on reading, so
    `window(t0, t1)` takes times on the analysis axis (microphone: perf_counter - session t0;
    file: video time, offset 0)."""

    def __init__(self, cap_s: float = 120.0):
        self._x = np.zeros(int(cap_s * SR), np.int16)
        self._lock = threading.Lock()
        self._t_base: float | None = None  # buffer-clock time of sample 0
        self._end = 0  # samples written
        self.offset = 0.0

    @classmethod
    def from_array(cls, x: np.ndarray, t_start: float) -> "AudioBuffer":
        b = cls(cap_s=0)
        b._x = np.ascontiguousarray(x, np.int16)
        b._t_base, b._end = float(t_start), len(x)
        return b

    @property
    def duration(self) -> float:
        return self._end / SR

    def add(self, t_start: float, block: np.ndarray) -> None:
        """Append a block whose first sample was captured at `t_start` (buffer clock). Small
        timestamp jitter is ignored (blocks of a stream are contiguous); longer gaps are
        filled with silence."""
        block = np.asarray(block, np.int16).ravel()
        with self._lock:
            if self._t_base is None:
                self._t_base = float(t_start)
            idx = int(round((t_start - self._t_base) * SR))
            if abs(idx - self._end) < 0.1 * SR or idx < self._end:
                idx = self._end
            need = idx + len(block)
            if need > len(self._x):
                new = np.zeros(max(need, 2 * len(self._x)), np.int16)
                new[:self._end] = self._x[:self._end]
                self._x = new
            self._x[self._end:idx] = 0
            self._x[idx:need] = block
            self._end = need

    def window(self, t0: float, t1: float) -> tuple[np.ndarray, float]:
        """Samples in [t0, t1] (analysis axis) as float32 in -1..1, and the time of the first
        returned sample. Empty if the buffer does not cover the window."""
        with self._lock:
            if self._t_base is None or t1 <= t0:
                return np.zeros(0, np.float32), t0
            base = self._t_base - self.offset
            a = max(int(np.floor((t0 - base) * SR)), 0)
            b = min(int(np.ceil((t1 - base) * SR)), self._end)
            if b <= a:
                return np.zeros(0, np.float32), t0
            return self._x[a:b].astype(np.float32) / 32768.0, base + a / SR


def load_file_audio(path: str | Path, start_s: float, end_s: float) -> AudioBuffer | None:
    """Decode [start_s, end_s] of a file's audio track to an AudioBuffer on video time.
    None if the file has no audio or ffmpeg is missing."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or end_s <= start_s:
        return None
    proc = subprocess.run(
        [ffmpeg, "-loglevel", "error", "-ss", f"{start_s:.3f}", "-t", f"{end_s - start_s:.3f}",
         "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
        capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    x = np.frombuffer(proc.stdout, np.int16)
    if len(x) < SR:  # no audio track (or under 1 s)
        return None
    return AudioBuffer.from_array(x, start_s)


# ---------------------------------------------------------------------------- microphone
def list_microphones() -> list[tuple[int, str]]:
    """(device index, name) of the input devices of one host API, so devices are not listed
    once per API. WASAPI is preferred on Windows (full device names; MME cuts them to 31
    bytes), else the default host API. Empty if sounddevice or PortAudio is unavailable."""
    try:
        import sounddevice as sd
        apis = sd.query_hostapis()
        api = next((a for a in apis if "wasapi" in a["name"].lower()),
                   apis[sd.default.hostapi])
        devs = sd.query_devices()
    except Exception:  # noqa: BLE001 - no PortAudio, no devices
        return []
    out = []
    for i in api["devices"]:
        d = devs[i]
        if d["max_input_channels"] > 0 and "mapper" not in d["name"].lower():
            out.append((i, d["name"]))
    return out


class Microphone:
    """Captures a microphone into an AudioBuffer stamped with time.perf_counter, the clock of
    the camera frames. Optionally also writes a 16 kHz mono WAV (for recordings); `buffer`
    None = WAV only (recording without analysis)."""

    def __init__(self, device: int | None, buffer: AudioBuffer | None,
                 wav_path: Path | None = None):
        self.device, self.buffer, self.wav_path = device, buffer, wav_path
        self._stream = None
        self._wav: wave.Wave_write | None = None
        self._rate = SR
        self.t_first: float | None = None  # perf_counter time of the first captured sample
        self.error: str | None = None

    def start(self) -> None:
        """Open the device (raises RuntimeError with a readable message)."""
        try:
            import sounddevice as sd
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Audio input unavailable: {exc}") from exc
        from scipy.signal import resample_poly  # here, not in the PortAudio callback
        self._resample_poly = resample_poly
        if self.wav_path is not None:
            self._wav = wave.open(str(self.wav_path), "wb")
            self._wav.setnchannels(1)
            self._wav.setsampwidth(2)
            self._wav.setframerate(SR)
        last_exc = None
        for rate in (SR, None):  # 16 kHz, else the device's native rate (resampled)
            try:
                rate = rate or int(sd.query_devices(self.device, "input")["default_samplerate"])
                self._rate = rate
                self._stream = sd.InputStream(
                    device=self.device, channels=1, samplerate=rate, dtype="int16",
                    blocksize=int(rate * 0.1), callback=self._callback)
                self._stream.start()
                return
            except Exception as exc:  # noqa: BLE001 - PortAudioError, ValueError
                last_exc = exc
                self._stream = None
        self.stop()
        raise RuntimeError(f"Microphone could not be opened: {last_exc}")

    def _callback(self, indata, frames, time_info, status) -> None:  # PortAudio thread
        t_start = time.perf_counter() - frames / self._rate
        try:  # time of the first sample according to the device, when the host API reports it
            lat = float(time_info.currentTime - time_info.inputBufferAdcTime)
            if 0 < lat < 1.0:
                t_start = time.perf_counter() - lat
        except Exception:  # noqa: BLE001
            pass
        x = indata[:, 0]
        if self._rate != SR:
            g = np.gcd(SR, self._rate)
            x = self._resample_poly(x.astype(np.float32), SR // g, self._rate // g)
            x = np.clip(x, -32768, 32767).astype(np.int16)
        if self.t_first is None:
            self.t_first = t_start
        if self.buffer is not None:
            self.buffer.add(t_start, x)
        if self._wav is not None:
            self._wav.writeframes(np.ascontiguousarray(x, np.int16).tobytes())

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None
        if self._wav is not None:
            self._wav.close()
            self._wav = None


def mux_audio(video: Path, wav: Path, offset_s: float, duration_s: float | None = None) -> bool:
    """Add `wav` as the audio track of `video` (in place). `offset_s` = time of the first audio
    sample minus time of the first video frame: positive pads the audio's start with silence
    (real samples, not a stream start time that some players ignore), negative (audio started
    first) trims it. `duration_s`: length of the video; the sound is cut (or left short) to
    it, so every video frame is kept (without it, the shorter stream sets the length).
    Returns False if muxing failed."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or not video.exists() or not wav.exists():
        return False
    tmp = video.with_name(video.stem + "_av.mp4")
    trim = ["-ss", f"{-offset_s:.3f}"] if offset_s < 0 else []
    pad = ["-af", f"adelay={1000 * offset_s:.0f}:all=1"] if offset_s >= 0.0005 else []
    length = ["-t", f"{duration_s:.3f}"] if duration_s else ["-shortest"]
    proc = subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(video), *trim,
         "-i", str(wav), *pad, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
         "-b:a", "96k",
         *length, "-movflags", "+faststart", str(tmp)],
        capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if proc.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(video)
    return True


# ---------------------------------------------------------------------------- features
@dataclass
class VoiceFrames:
    """Per 10 ms frame. t = frame centre (analysis axis)."""
    t: np.ndarray
    db: np.ndarray  # loudness dBFS
    speech: np.ndarray  # bool
    f0: np.ndarray  # Hz, NaN where unvoiced / not speech

    def __len__(self) -> int:
        return len(self.t)


def _frames(x: np.ndarray) -> np.ndarray:
    if len(x) < WIN:
        return np.zeros((0, WIN), np.float32)
    return np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP]


def loudness_db(x: np.ndarray) -> np.ndarray:
    """Frame loudness (dBFS, WIN window every HOP) via a running sum of squares: O(n)."""
    n = (len(x) - WIN) // HOP + 1 if len(x) >= WIN else 0
    if n <= 0:
        return np.zeros(0)
    cs = np.concatenate([[0.0], np.cumsum(np.asarray(x, np.float64) ** 2)])
    start = np.arange(n) * HOP
    ms = np.maximum(cs[start + WIN] - cs[start], 0.0) / WIN
    return 20 * np.log10(np.sqrt(ms) + 1e-9)


def noise_floor(db: np.ndarray) -> float:
    return float(np.percentile(db, NOISE_PCT)) if len(db) else -90.0


def pitch(fr: np.ndarray) -> np.ndarray:
    """F0 (Hz) per frame by normalised autocorrelation (FFT), NaN where not voiced."""
    out = np.full(len(fr), np.nan)
    if not len(fr):
        return out
    w = np.hanning(WIN).astype(np.float32)
    nfft = 2 * WIN
    spec = np.fft.rfft((fr - fr.mean(1, keepdims=True)) * w, nfft)
    ac = np.fft.irfft(np.abs(spec) ** 2, nfft)[:, :WIN]
    lo, hi = int(SR / F0_MAX), int(SR / F0_MIN)
    k = lo + np.argmax(ac[:, lo:hi], axis=1)
    peak = ac[np.arange(len(fr)), k] / np.maximum(ac[:, 0], 1e-12)
    ok = (peak > VOICED_AC) & (ac[:, 0] > 1e-9)
    out[ok] = SR / k[ok]
    return out


def voice_frames(x: np.ndarray, t_start: float, floor_db: float | None = None) -> VoiceFrames:
    """Features of the samples `x` (float, -1..1) whose first sample is at `t_start`.
    `floor_db`: noise floor from a longer context (default: from `x` itself)."""
    fr = _frames(x)
    db = loudness_db(x)
    floor = noise_floor(db) if floor_db is None else floor_db
    speech = (db > floor + SPEECH_DB) & (db > MIN_SPEECH_DBFS)
    f0 = np.full(len(fr), np.nan)
    if speech.any():
        f0[speech] = pitch(fr[speech])
    t = t_start + (np.arange(len(fr)) * HOP + WIN / 2) / SR
    return VoiceFrames(t=t, db=db, speech=speech, f0=f0)


def syllable_count(vf: VoiceFrames) -> int:
    """Peaks of the smoothed loudness envelope inside speech (~ syllable nuclei)."""
    if len(vf) < 15:
        return 0
    from scipy import signal
    env = signal.savgol_filter(vf.db, 11, 2)
    pk, _ = signal.find_peaks(env, prominence=4, distance=10)
    return int(vf.speech[pk].sum())


def summarize(vf: VoiceFrames, t0: float, t1: float) -> dict:
    """Voice statistics over frames with t0 <= t < t1."""
    m = (vf.t >= t0) & (vf.t < t1)
    n = int(m.sum())
    nan = float("nan")
    if n == 0:
        return {"speech_frac": nan, "f0_hz": nan, "loudness_db": nan, "syllable_rate": nan}
    sp = vf.speech[m]
    f0 = vf.f0[m]
    sub = VoiceFrames(vf.t[m], vf.db[m], sp, f0)
    speech_s = sp.sum() / FRAME_HZ
    return {
        "speech_frac": float(sp.mean()),
        "f0_hz": float(np.nanmedian(f0)) if np.isfinite(f0).sum() >= 5 else nan,
        "loudness_db": float(vf.db[m][sp].mean()) if sp.any() else nan,
        "syllable_rate": syllable_count(sub) / speech_s if speech_s >= 0.5 else nan,
    }


def speaking_correlation(jaw_open: np.ndarray, loud_db: np.ndarray, fs: float) -> float:
    """Correlation between jaw-motion energy (|d jaw_open|, ~0.3 s smoothing) and the loudness
    envelope, both sampled at `fs` on the same grid. High when the tracked face is the one
    talking; low for an off-screen voice. NaN if there is too little data."""
    j = np.asarray(jaw_open, float)
    a = np.asarray(loud_db, float)
    ok = np.isfinite(j) & np.isfinite(a)
    if ok.sum() < 2 * fs:
        return float("nan")
    k = max(int(0.3 * fs), 1)
    kern = np.ones(k) / k
    jf = np.where(np.isfinite(j), j, np.nanmedian(j))
    jm = np.convolve(np.abs(np.diff(jf, prepend=jf[0])), kern, "same")
    af = np.convolve(np.where(np.isfinite(a), a, np.nanmin(a[ok])), kern, "same")
    x, y = jm[ok], af[ok]
    if x.std() < 1e-6 or y.std() < 1e-6:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def loudness_on_grid(vf: VoiceFrames, grid: np.ndarray) -> np.ndarray:
    """Frame loudness interpolated onto a (video) time grid; NaN outside the audio."""
    if len(vf) < 2:
        return np.full(len(grid), np.nan)
    out = np.interp(grid, vf.t, vf.db, left=np.nan, right=np.nan)
    return out


def f0_semitones(f0_hz) -> np.ndarray:
    """Semitones relative to 100 Hz (a log scale, so z-scores treat high and low voices alike)."""
    f = np.asarray(f0_hz, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 12 * np.log2(f / 100.0)
