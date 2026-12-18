import csv
import json

import cv2
import numpy as np
import pytest

from vhr import hands, live, stress
from vhr.face import ROI_NAMES, FrameMeasure
from vhr.hands import HAND_ROIS, HandMeasure

# A right hand, palm towards the camera, fingers up, in image pixels (y down): seen palm-on,
# the thumb (1-4) and index (5-8) are on the image left of the pinky (17-20).
RIGHT_PALM = np.array([
    (300, 400),                                          # 0 wrist
    (262, 382), (238, 352), (222, 322), (212, 296),      # thumb
    (265, 300), (260, 260), (258, 235), (256, 212),      # index
    (300, 295), (300, 250), (300, 223), (300, 198),      # middle
    (335, 300), (338, 258), (340, 233), (341, 211),      # ring
    (365, 315), (372, 282), (376, 262), (379, 244),      # pinky
], dtype=float)


def mirror(px, x0=300.0):
    out = px.copy()
    out[:, 0] = 2 * x0 - out[:, 0]
    return out


def area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def inside(poly, pts):
    c = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
    return [cv2.pointPolygonTest(c, (float(x), float(y)), False) >= 0 for x, y in pts]


# ---------------------------------------------------------------------------- geometry
def test_palm_polygon_shrunk_inside_hand():
    full = RIGHT_PALM[list(hands.PALM_IDX)]
    palm = hands.palm_polygon(RIGHT_PALM)
    assert area(palm) == pytest.approx(0.75 ** 2 * area(full), rel=1e-6)
    assert all(inside(full, palm))
    assert np.allclose(palm.mean(axis=0), full.mean(axis=0))


def test_fingertip_quads_at_the_tips():
    polys = hands.hand_polygons(RIGHT_PALM)
    assert len(polys) == len(HAND_ROIS)
    size = hands.hand_size(RIGHT_PALM)
    for poly, (tip, dip) in zip(polys[1:], hands.FINGER_SEGS):
        assert poly.shape == (4, 2)
        mid = 0.5 * (RIGHT_PALM[tip] + RIGHT_PALM[dip])
        assert np.allclose(poly.mean(axis=0), mid)
        assert all(inside(poly, [mid]))
        # quad width = 2 x half-width across the segment
        assert np.linalg.norm(poly[0] - poly[3]) == pytest.approx(2 * hands.FINGER_HALF_W * size)
        # it spans the distal segment, not the whole finger
        assert not inside(poly, [RIGHT_PALM[dip - 1]])[0]


def test_roi_skin_mean_masks_bad_pixels():
    skin_bgr = (110, 150, 205)
    img = np.zeros((100, 100, 3), np.uint8)
    img[:] = skin_bgr
    img[20:30, 20:80] = 0  # dark (shadow)
    img[30:35, 20:80] = 255  # blown out (glare)
    img[35:40, 20:80] = (0, 0, 200)  # saturated red (S = 255)
    poly = np.array([(20, 20), (79, 20), (79, 79), (20, 79)], float)
    mean = hands.roi_skin_mean(img, poly)
    assert np.allclose(mean, skin_bgr[::-1])
    img[40:75, 20:80] = 0  # most of the polygon dark -> unusable
    assert np.isnan(hands.roi_skin_mean(img, poly)).all()
    assert np.isnan(hands.roi_skin_mean(img, np.array([(1, 1), (3, 1), (3, 3)], float))).all()


def test_palm_facing_left_right_palm_back_edge_on():
    assert hands.palm_facing(RIGHT_PALM, "Right") is True
    assert hands.palm_facing(mirror(RIGHT_PALM), "Right") is False  # back of the right hand
    assert hands.palm_facing(mirror(RIGHT_PALM), "Left") is True  # left palm
    assert hands.palm_facing(RIGHT_PALM, "Left") is False  # back of the left hand
    edge = RIGHT_PALM.copy()
    edge[:, 0] = 300 + 0.1 * (edge[:, 0] - 300)  # rotated to edge-on
    assert hands.palm_facing(edge, "Right") is None


def test_hand_motion_in_hand_sizes_per_second():
    size = hands.hand_size(RIGHT_PALM)
    moved = RIGHT_PALM + (0.5 * size, 0)
    assert hands.hand_motion(RIGHT_PALM, moved, 0.5, size) == pytest.approx(1.0)
    assert hands.face_overlap(np.array([0.1, 0.1, 0.3, 0.3]), np.array([0.2, 0.0, 0.6, 0.6])) \
        == pytest.approx(0.5)
    assert hands.face_overlap(np.array([0.1, 0.1, 0.3, 0.3]), None) == 0.0


# ---------------------------------------------------------------------------- LiveAnalyzer
SIG = np.array([0.33, 0.77, 0.53])


def pulse_rgb(t, bpm, base, n, rng, amp=0.003, noise=0.002):
    ph = 2 * np.pi * bpm / 60 * t
    p = np.sin(ph) + 0.3 * np.sin(2 * ph)
    rgb = np.tile(np.asarray(base) * (1 + amp * p * SIG), (n, 1))
    return rgb * (1 + noise * rng.standard_normal((n, 3)))


def face(t, bpm, rng):
    return FrameMeasure(rgb=pulse_rgb(t, bpm, (180, 130, 110), len(ROI_NAMES), rng),
                        bbox=np.array([0.3, 0.2, 0.6, 0.7]), polys=np.zeros((26, 2)),
                        blink=0.05, pose=np.array([0.0, 0.0, 1.0, 2.0, 0.5]))


def hand(t, bpm, rng, motion=0.1, covers=False):
    rgb = pulse_rgb(t, bpm, (200, 150, 130), len(HAND_ROIS), rng, amp=0.004)
    if covers:
        rgb[:] = np.nan
    return HandMeasure(rgb=rgb, bbox=np.array([0.65, 0.3, 0.9, 0.8]), polys=np.zeros((28, 2)),
                       poly_sizes=(6, 4, 4, 4, 4, 4), palm_facing=True, motion=motion,
                       covers_face=covers)


def run(seconds=30, face_bpm=72.0, hand_bpm=72.0, hands_on=True, hand_fn=None, seed=0):
    rng = np.random.default_rng(seed)
    rng_h = np.random.default_rng(seed + 100)  # own stream: the face noise never depends on it
    an = live.LiveAnalyzer("pos", hands=hands_on)
    n = int(seconds * 30)
    times = np.arange(n) / 30 + rng.uniform(-0.1, 0.1, n) / 30
    states, next_tick = [], 0.0
    for t in times:
        h = hand_fn(t, rng_h) if hand_fn else hand(t, hand_bpm, rng_h)
        an.add(float(t), face(t, face_bpm, rng), hand=h)
        if t >= next_tick:
            st = an.tick()
            if st is not None:
                states.append(st)
            next_tick = t + 1.0
    return an, states


def test_live_hand_matches_face_pulse():
    an, states = run()
    late = [s for s in states if s.t > 20]
    assert late and all(s.hand_valid and s.hand_status == "ok" for s in late)
    assert np.median([s.hand_bpm for s in late]) == pytest.approx(72, abs=2)
    assert np.median([s.face_hand_delta for s in late]) <= 2
    assert all(s.palm_facing is True for s in late)
    assert "hand_bpm" in an.overlay_data()


def test_live_moving_absent_or_covering_hand_is_invalid():
    _, moving = run(hand_fn=lambda t, rng: hand(t, 72, rng, motion=1.5))
    assert all(not s.hand_valid and s.hand_status == "hand moving" for s in moving)
    _, absent = run(hand_fn=lambda t, rng: None)
    assert all(not s.hand_valid and s.hand_status == "no hand" for s in absent)
    _, cover = run(hand_fn=lambda t, rng: hand(t, 72, rng, covers=True))
    assert all(not s.hand_valid and s.hand_status == "hand covers face" for s in cover)
    # a hand that later disappears turns invalid within a couple of seconds
    _, gone = run(hand_fn=lambda t, rng: hand(t, 72, rng) if t < 20 else None)
    assert [s for s in gone if s.t > 21] and all(not s.hand_valid for s in gone if s.t > 21)


def test_live_no_hand_leaves_face_confidence_unchanged():
    _, off = run(hands_on=False)
    _, absent = run(hand_fn=lambda t, rng: None)
    assert [s.confidence for s in off] == [s.confidence for s in absent]
    assert [s.bpm for s in off] == [s.bpm for s in absent]
    assert all(np.isnan(s.hand_bpm) and s.hand_status == "" for s in off)


def test_live_disagreeing_hand_lowers_confidence():
    _, agree = run()
    _, differ = run(hand_bpm=100.0)
    late_a = [s for s in agree if s.t > 20]
    late_d = [s for s in differ if s.t > 20]
    assert all(s.hand_valid for s in late_d)
    assert np.median([s.face_hand_delta for s in late_d]) > 20
    assert np.mean([s.confidence for s in late_d]) < np.mean([s.confidence for s in late_a])


def test_finalize_writes_hand_columns_and_summary(tmp_path):
    an, _ = run(seconds=25)
    summary, md, files = an.finalize(tmp_path)
    with open(files["csv"], newline="") as f:
        rows = list(csv.DictReader(f))
    for col in ("hand_bpm", "hand_snr", "hand_valid", "face_hand_delta", "q_hand"):
        assert col in rows[0]
    hd = json.loads(files["json"].read_text())["hand"]
    assert hd["valid_seconds_pct"] > 50 and hd["median_delta_bpm"] <= 3
    assert hd["agree_pct"] > 80 and hd["palm_facing_pct"] == 100.0
    assert "**Hand**" in md


def test_finalize_without_hands_has_no_hand_output(tmp_path):
    an, _ = run(seconds=15, hands_on=False)
    summary, md, files = an.finalize(tmp_path)
    header = files["csv"].read_text().splitlines()[0].split(",")
    assert not any(c.startswith("hand") or c == "q_hand" for c in header)
    assert "hand" not in summary and "**Hand**" not in md


# ---------------------------------------------------------------------------- confidence
def _inputs(n=40, seed=0):
    rng = np.random.default_rng(seed)
    bpm = 70 + rng.normal(0, 2, n)
    snr = rng.uniform(-6, 2, n)
    face_ratio = np.ones(n)
    motion = rng.uniform(0, 0.4, n)
    roi = bpm[:, None] + rng.normal(0, 3, (n, 3))
    return snr, face_ratio, motion, roi, bpm


def test_confidence_unchanged_without_hand():
    args = _inputs()
    c0 = stress.confidence_components(*args)
    c1 = stress.confidence_components(*args, hand_bpm=None, hand_valid=None)
    assert set(c0) == set(c1) == {"q_face", "q_snr", "q_motion", "q_agree"}
    assert all(np.array_equal(c0[k], c1[k]) for k in c0)
    assert np.array_equal(stress.confidence(*args), stress.confidence(*args, hand_bpm=None))
    assert np.array_equal(stress.confidence(*args), stress.confidence(*args, components=c1))


def test_hand_agreement_factor_values():
    bpm = np.full(6, 70.0)
    hb = np.array([70.0, 75.0, 80.0, 90.0, 70.0, np.nan])
    hv = np.array([True, True, True, True, False, True])
    q = stress.hand_agreement(bpm, hb, hv)
    assert q == pytest.approx([1.2, 1.03, 0.75, 0.6, 1.0, 1.0], abs=0.01)


def test_agreement_raises_disagreement_lowers_confidence():
    args = _inputs()
    bpm = args[-1]
    base = stress.confidence(*args)
    valid = np.ones(len(bpm), bool)
    up = stress.confidence(*args, hand_bpm=bpm + 1, hand_valid=valid)
    down = stress.confidence(*args, hand_bpm=bpm + 15, hand_valid=valid)
    invalid = stress.confidence(*args, hand_bpm=bpm + 15, hand_valid=~valid)
    assert np.all(up >= base) and up.mean() > base.mean() and up.max() <= 100
    assert np.all(down < base + 1e-9) and down.mean() < 0.8 * base.mean()
    assert np.array_equal(invalid, base)


def test_limiting_factor_names_face_hand_disagreement():
    n = 10
    c = {"q_face": np.ones(n), "q_snr": np.full(n, 0.9), "q_motion": np.ones(n),
         "q_agree": np.full(n, 0.9), "q_hand": np.full(n, 0.6)}
    conf = np.full(n, 30.0)
    assert set(stress.limiting_factor(c, conf)) == {"Face and hand disagree"}
    c["q_hand"] = np.full(n, 1.2)  # agreement is never the limiting factor
    assert "Face and hand disagree" not in stress.limiting_factor(c, conf)
    del c["q_hand"]
    assert "Face and hand disagree" not in stress.limiting_factor(c, conf)
