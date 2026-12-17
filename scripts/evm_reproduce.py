"""Reproduce the SIGGRAPH 2012 EVM results and compare them with the authors' published videos.

Downloads the source and result videos from the MIT project page into data/evm_ref/ (once),
runs our implementation with the reference parameters and reports, for the pixels that the
reference actually changes, the per-pixel temporal correlation and the amplitude ratio of
(output - source) between ours and MIT's. 1.0 / 1.0 = identical magnification signal.

    python scripts/evm_reproduce.py              # face, wrist, face2-motion, face2-color, baby, baby2
    python scripts/evm_reproduce.py face wrist   # selected cases
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vhr.face import ensure_file  # noqa: E402
from vhr.magnify import PRESETS, run_magnify  # noqa: E402
from vhr.video import iter_frames, probe  # noqa: E402

BASE = "https://people.csail.mit.edu/mrub/evm/video/"
REF = ROOT / "data" / "evm_ref"
OUT = ROOT / "output" / "magnify"
CASES = {  # preset: (source video, MIT result video)
    "face": ("face.mp4", "face-ideal-from-0.83333-to-1-alpha-50-level-4-chromAtn-1.mp4"),
    "wrist": ("wrist.mp4", "wrist-iir-r1-0.4-r2-0.05-alpha-10-lambda_c-16-chromAtn-0.1.mp4"),
    "face2-motion": ("face2.mp4", "face2-butter-from-0.5-to-10-alpha-20-lambda_c-80-chromAtn-0.mp4"),
    "face2-color": ("face2.mp4", "face2-ideal-from-0.83333-to-1-alpha-50-level-6-chromAtn-1.mp4"),
    "baby": ("baby.mp4", "baby-iir-r1-0.4-r2-0.05-alpha-10-lambda_c-16-chromAtn-0.1.mp4"),
    "baby2": ("baby2.mp4", "baby2-ideal-from-2.3333-to-2.6667-alpha-150-level-6-chromAtn-1.mp4"),
}


def fetch(name: str) -> Path:
    return ensure_file(BASE + name, REF / name, 10_000)


def read_blurred(path: Path, sigma: float = 4.0) -> np.ndarray:
    meta = probe(path)
    return np.stack([cv2.GaussianBlur(f.astype(np.float32), (0, 0), sigma)
                     for _, f in iter_frames(meta, 0, meta.frame_count)])


def compare(ours: Path, ref: Path, src: Path) -> tuple[float, float]:
    o, r, s = read_blurred(ours), read_blurred(ref), read_blurred(src)
    n = min(len(o), len(r), len(s))
    do, dr = o[:n] - s[:n], r[:n] - s[:n]
    do -= do.mean(0)
    dr -= dr.mean(0)
    corr = (do * dr).sum(0) / np.sqrt((do ** 2).sum(0) * (dr ** 2).sum(0) + 1e-9)
    sd_r = dr.std(0)
    active = sd_r > np.percentile(sd_r, 80)
    return float(corr[active].mean()), float(do.std(0)[active].mean() / sd_r[active].mean())


def main(names: list[str]) -> None:
    print(f"{'case':14s} {'corr':>6s} {'amp':>6s}")
    for name in names or list(CASES):
        src_name, res_name = CASES[name]
        src, ref = fetch(src_name), fetch(res_name)
        ours = run_magnify(src, PRESETS[name], OUT / f"{name}_ours.mp4").path
        c, a = compare(ours, ref, src)
        print(f"{name:14s} {c:6.2f} {a:6.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
