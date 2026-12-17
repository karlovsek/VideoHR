import shutil
import subprocess
import time

import cv2
import numpy as np
import pytest

from vhr.filesource import FileSource
from vhr.camera import Recorder

FPS = 30
SECONDS = 3


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """3 s synthetic clip; every frame encodes its index in the brightness of the top band."""
    path = tmp_path_factory.mktemp("fs") / "clip.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (160, 120))
    for i in range(FPS * SECONDS):
        img = np.full((120, 160, 3), 40, np.uint8)
        img[:20] = 2 * i + 10
        w.write(img)
    w.release()
    return path


def frame_index(img) -> int:
    return int(round((float(img[2:18, 10:150].mean()) - 10) / 2))


def drain(src, timeout=10.0):
    out, t_end = [], time.perf_counter() + timeout
    while not src.done and time.perf_counter() < t_end:
        out += src.get_all(0.2)
    return out + src.get_all(0.01)


def play(video, **kw):
    src = FileSource(video, **kw)
    src.open()
    src.start()
    try:
        return src, drain(src)
    finally:
        src.stop()


def test_fast_mode_delivers_every_frame(video):
    src, frames = play(video, realtime=False)
    assert len(frames) == FPS * SECONDS
    assert src.done
    t = np.array([f.t for f in frames])
    np.testing.assert_allclose(t, np.arange(FPS * SECONDS) / FPS)
    idx = np.array([frame_index(f.image) for f in frames])
    assert np.all(np.abs(idx - np.arange(len(frames))) <= 1)  # JPEG shifts brightness a bit
    assert src.dropped == 0 and src.size == (160, 120)


def test_start_end_clip_keeps_source_time(video):
    src, frames = play(video, start_s="0:01", end_s=2.0, realtime=False)
    assert len(frames) == FPS
    assert frames[0].t == pytest.approx(1.0)
    assert frames[-1].t == pytest.approx(2.0 - 1 / FPS)
    assert abs(frame_index(frames[0].image) - FPS) <= 1
    assert src.end_time - src.start_time == pytest.approx(1.0)


def test_invalid_range(video):
    with pytest.raises(ValueError):
        FileSource(video, start_s=2, end_s=1).open()
    with pytest.raises(ValueError):
        FileSource(video, start_s=10).open()
    with pytest.raises(FileNotFoundError):
        FileSource(video.with_name("missing.mp4")).open()


def test_seek_increments_generation(video):
    src = FileSource(video, realtime=False, queue_len=5)
    src.open()
    src.start()
    try:
        first = src.get_all(1.0)
        assert first and first[0].generation == 0
        src.seek(2.0)
        frames = drain(src)
    finally:
        src.stop()
    new = [f for f in frames if f.generation == 1]
    assert new and all(f.generation == 1 for f in frames[frames.index(new[0]):])
    assert new[0].t == pytest.approx(2.0)
    assert abs(frame_index(new[0].image) - 2 * FPS) <= 1
    assert new[-1].t == pytest.approx(SECONDS - 1 / FPS)


def test_pause_stops_delivery(video):
    src = FileSource(video, end_s=1.5, realtime=True)
    src.open()
    src.start()
    try:
        frames = src.get_all(1.0)
        assert frames
        src.pause()
        time.sleep(0.1)
        frames += src.get_all(0.01)  # frames produced before the pause took effect
        assert src.get_all(0.5) == []
        src.resume()
        frames += drain(src)
    finally:
        src.stop()
    # nothing lost or mislabelled across the pause
    assert [f.seq for f in frames] == list(range(int(1.5 * FPS)))
    idx = np.array([frame_index(f.image) for f in frames])
    assert np.all(np.abs(idx - np.arange(len(frames))) <= 1)


def test_realtime_paces_by_video_time(video):
    a = time.perf_counter()
    src, frames = play(video, start_s=0, end_s=1.5, realtime=True)
    elapsed = time.perf_counter() - a
    assert len(frames) == int(1.5 * FPS)
    assert 1.3 <= elapsed <= 2.5


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_recorder_adds_source_audio(tmp_path):
    ff = shutil.which("ffmpeg")
    src = tmp_path / "src.mp4"
    subprocess.run([ff, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=30",
                    "-f", "lavfi", "-i", "sine=frequency=440", "-t", "3", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)], check=True)
    out = tmp_path / "out.mp4"
    rec = Recorder(out, 160, 120, 30.0, audio=(src, 1.0, 2.0))
    for i in range(30):  # 1 s of video: -shortest trims the 2 s of audio to it
        rec.write(np.full((120, 160, 3), i, np.uint8), block=True)
    rec.close()
    probe = subprocess.run([ff, "-hide_banner", "-i", str(out)], capture_output=True, text=True)
    assert "Audio:" in probe.stderr and "Video:" in probe.stderr
