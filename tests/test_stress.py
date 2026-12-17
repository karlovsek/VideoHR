import numpy as np

from vhr import hrv, stress


def test_arousal_monotonic_with_hr_elevation():
    n = 120
    conf = np.full(n, 90.0)
    scores = []
    for elev in [0, 4, 8, 12, 30]:  # z-scores saturate at +-3 (15 BPM with 5 BPM floor)
        bpm = np.full(n, 70.0) + np.random.default_rng(0).normal(0, 1, n)
        bpm[80:100] += elev
        res = stress.arousal(bpm, conf)
        scores.append(res.score[85:95].mean())
    assert all(b > a for a, b in zip(scores, scores[1:]))
    assert scores[-1] > 65


def test_low_confidence_pulls_to_neutral():
    n = 120
    bpm = np.full(n, 70.0)
    bpm[80:100] = 110
    high = stress.arousal(bpm, np.full(n, 95.0)).score[85:95].mean()
    low = stress.arousal(bpm, np.full(n, 10.0)).score[85:95].mean()
    assert abs(low - 50) < abs(high - 50)
    assert abs(low - 50) < 6
    assert stress.arousal(bpm, np.full(n, 10.0)).labels[90] == "Unreliable"


def test_confidence_drops_with_noise_and_missing_face():
    n = 10
    bpm = np.full(n, 70.0)
    roi = np.full((n, 3), 70.0)
    good = stress.confidence(np.full(n, 8.0), np.ones(n), np.zeros(n), roi, bpm)
    bad_snr = stress.confidence(np.full(n, -8.0), np.ones(n), np.zeros(n), roi, bpm)
    no_face = stress.confidence(np.full(n, 8.0), np.full(n, 0.2), np.zeros(n), roi, bpm)
    disagree = stress.confidence(np.full(n, 8.0), np.ones(n), np.zeros(n),
                                 np.array([[70.0, 110.0, 50.0]] * n), bpm)
    assert good.min() > 80
    assert (bad_snr < good).all() and (no_face < good).all() and (disagree < good).all()


def test_blink_detection_and_rate():
    fps = 30.0
    s = np.zeros(int(60 * fps))
    for k in range(15):  # 15 blinks in a minute
        i = int((2 + 3.8 * k) * fps)
        s[i:i + 5] = 0.9
    onsets = hrv.detect_blinks(s, fps)
    assert len(onsets) == 15
    rate = hrv.blink_rate(onsets, np.ones(len(s), bool), fps, np.array([30.0]))
    assert 10 < rate[0] < 20


def test_rmssd_from_regular_ibis():
    fps = 30.0
    rng = np.random.default_rng(0)
    ibis = 0.8 + rng.normal(0, 0.03, 100)
    peaks = np.round(np.cumsum(ibis) * fps).astype(int)
    ibi_t, ibi = hrv.clean_ibis(peaks, fps)
    rmssd, sdnn = hrv.rolling_hrv(ibi_t, ibi, np.array([40.0]))
    assert 20 < rmssd[0] < 80 and 10 < sdnn[0] < 60


def test_noise_only_input_is_rarely_reliable():
    """Null calibration: RGB traces without any pulse must almost never reach 'reliable'."""
    from vhr import rppg
    fps, n = 30.0, 240 * 30
    rng = np.random.default_rng(7)
    pulses = []
    for _ in range(3):
        rgb = np.array([180.0, 130.0, 110.0]) * (1 + 0.003 * rng.standard_normal((n, 3)))
        rgb *= 1 + 0.002 * np.cumsum(rng.standard_normal((n, 1)), 0) / 30
        pulses.append(rppg.extract_pulse(rgb, fps, "pos", 0.7, 3.5))
    p = np.stack(pulses, 1)
    tr = rppg.estimate_hr(p, np.ones_like(p, bool), fps, 0.7, 3.5)
    conf = stress.confidence(tr.snr, np.ones(len(tr.t)), np.full(len(tr.t), 0.2), tr.roi_bpm, tr.bpm)
    assert np.mean(conf >= stress.RELIABLE_CONF) < 0.06


def _comps(n, **over):
    c = {k: np.ones(n) for k in ("q_face", "q_snr", "q_motion", "q_agree")}
    c.update({k: np.full(n, v) for k, v in over.items()})
    return c


def test_limiting_factor_labels():
    n = 4
    low = np.full(n, 10.0)
    assert stress.limiting_factor(_comps(n), np.full(n, 90.0)) == ["OK"] * n
    assert stress.limiting_factor(_comps(n, q_motion=0.01), low)[0] == "Head motion"
    assert stress.limiting_factor(_comps(n, q_face=0.1), low)[0] == "No face"
    assert stress.limiting_factor(_comps(n, q_agree=0.05), low)[0] == "Regions disagree"
    assert stress.limiting_factor(_comps(n, q_snr=0.01), low)[0] == "Weak pulse signal"
    static = np.array([0.95, 0.95, 0.2, np.nan])
    r = stress.limiting_factor(_comps(n, q_agree=0.05), low, static)
    assert r == [stress.STATIC_REASON] * 2 + ["Regions disagree"] * 2
    # motion is not a compression symptom: keep the label even in a static scene
    assert stress.limiting_factor(_comps(n, q_motion=0.01), low, static)[0] == "Head motion"


def test_components_reproduce_confidence():
    n = 20
    rng = np.random.default_rng(1)
    bpm = 70 + rng.normal(0, 2, n)
    roi = bpm[:, None] + rng.normal(0, 4, (n, 3))
    args = (rng.normal(0, 3, n), np.ones(n), np.full(n, 0.3), roi, bpm)
    c = stress.confidence_components(*args)
    raw = 100 * c["q_face"] * np.sqrt(c["q_snr"]) * c["q_motion"] ** 0.25 * c["q_agree"]
    np.testing.assert_allclose(stress.confidence(*args), stress._rolling_mean(raw, stress.CONF_SMOOTH_S))


def test_smoothed_confidence_has_no_single_second_dips():
    n = 60
    bpm = np.full(n, 70.0)
    roi = np.full((n, 3), 70.0)
    roi[20] = [70.0, 110.0, 40.0]  # one second where the regions disagree
    roi[41] = [70.0, 110.0, 40.0]
    conf = stress.confidence(np.full(n, 8.0), np.ones(n), np.zeros(n), roi, bpm)
    assert conf.min() >= stress.RELIABLE_CONF  # 80 -> 0 -> 80 becomes a shallow dip
    assert not np.any((conf[1:-1] < 20) & (conf[:-2] >= 60) & (conf[2:] >= 60))
    # missing estimates stay at zero
    bpm[30] = np.nan
    assert stress.confidence(np.full(n, 8.0), np.ones(n), np.zeros(n), roi, bpm)[30] == 0


def test_arousal_without_voice_is_unchanged_and_voice_raises_score():
    n = 120
    rng = np.random.default_rng(5)
    bpm = 70 + rng.normal(0, 1, n)
    conf = np.full(n, 90.0)
    base = stress.arousal(bpm, conf)
    again = stress.arousal(bpm, conf, voice=None)
    np.testing.assert_array_equal(base.score, again.score)
    voice = np.full((n, 2), np.nan)
    voice[:100] = np.column_stack([10 + rng.normal(0, 1, 100), -30 + rng.normal(0, 2, 100)])
    voice[80:100] += [5.0, 9.0]  # higher pitch and louder while speaking
    with_voice = stress.arousal(bpm, conf, voice=voice)
    assert with_voice.score[85:95].mean() > base.score[85:95].mean() + 3
    assert "voice" in with_voice.components and "voice" not in base.components
