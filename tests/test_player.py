import numpy as np

from vhr.player import CHANNELS, RATE, AudioPlayer


def _player_with(t0: float, seconds: float) -> AudioPlayer:
    """Player whose buffer holds `seconds` of audio from video time t0; every sample's value
    is its own index, so the output shows which time was played."""
    p = AudioPlayer("unused.mp4", clock=lambda: None)
    p._t = t0
    idx = np.arange(int(seconds * RATE)) % 30000
    p.push(np.repeat(idx[:, None], CHANNELS, axis=1).astype(np.int16))
    return p


def _out(n=RATE // 50):
    return np.zeros((n, CHANNELS), np.int16)


def test_plays_in_sync():
    p = _player_with(10.0, 1.0)
    out = _out()
    p.fill(out, 10.0)
    assert out[0, 0] == 0 and out[-1, 0] == len(out) - 1
    p.fill(out, 10.0 + len(out) / RATE)
    assert out[0, 0] == len(out)


def test_small_offset_is_ignored():
    p = _player_with(10.0, 1.0)
    out = _out()
    p.fill(out, 10.03)  # 30 ms: under the tolerance, no click
    assert out[0, 0] == 0


def test_audio_behind_skips_ahead():
    p = _player_with(10.0, 1.0)
    out = _out()
    p.fill(out, 10.2)  # picture 200 ms ahead
    assert out[0, 0] == int(0.2 * RATE)


def test_audio_ahead_waits_with_silence():
    p = _player_with(10.0, 1.0)
    out = _out()
    p.fill(out, 9.9)  # picture 100 ms behind the audio
    assert not out.any() and p._t == 10.0


def test_no_video_time_gives_silence():
    p = _player_with(10.0, 1.0)
    out = _out()
    p.fill(out, None)
    assert not out.any() and p._t == 10.0


def test_jump_requests_decoder_restart():
    p = _player_with(10.0, 1.0)
    out = _out()
    p.fill(out, 25.0)  # seek
    assert not out.any() and p._want == 25.0
