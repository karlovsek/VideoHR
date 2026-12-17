"""Video magnification CLI (Eulerian colour/motion and phase-based Riesz).

Examples
--------
python magnify.py --file data/evm_ref/face.mp4 --preset face --side-by-side
python magnify.py --file data/evm_ref/wrist.mp4 --preset wrist-riesz --side-by-side
python magnify.py --url "https://www.youtube.com/watch?v=..." --preset pulse-auto --stabilize --start 0:10 --end 0:25
python magnify.py --file clip.mp4 --method riesz --alpha 25 --fl 0.8 --fh 2
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

from vhr.config import parse_time
from vhr.console import ConsoleProgress
from vhr.magnify import PRESETS, MagnifyParams, default_out_path, resolve_source, run_magnify

# CLI flags that override MagnifyParams fields of the same name
OVERRIDES = {"method": str, "alpha": float, "fl": float, "fh": float, "level": int,
             "lambda_c": float, "r1": float, "r2": float, "chrom_atten": float, "sigma": float,
             "noise_floor": float}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Eulerian / phase-based video magnification.")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--url", help="YouTube (yt-dlp) URL")
    src.add_argument("--file", help="local video")
    p.add_argument("--list", action="store_true", help="list presets and exit")
    p.add_argument("--preset", choices=sorted(PRESETS), help="parameter preset (see --list)")
    for name, typ in OVERRIDES.items():
        p.add_argument("--" + name.replace("_", "-"), type=typ, dest=name,
                       choices=["color", "iir", "butter", "riesz"] if name == "method" else None,
                       help=f"override preset {name}")
    p.add_argument("--start", help="clip start (s or mm:ss)")
    p.add_argument("--end", help="clip end (s or mm:ss)")
    p.add_argument("--max-width", type=int, help="downscale wide videos first (faster)")
    p.add_argument("--side-by-side", action="store_true", help="original | magnified")
    p.add_argument("--face-mask", action="store_true",
                   help="magnify only facial skin (for talking people / moving backgrounds)")
    p.add_argument("--stabilize", action="store_true",
                   help="colour only: align the face before magnifying (moving heads)")
    p.add_argument("--out", help="output .mp4 (default output/magnify/<name>_<preset>.mp4)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    a = parser.parse_args(argv)
    if a.list:
        for name, pr in PRESETS.items():
            print(f"{name:13s} {pr.describe()}")
        return 0
    if not (a.url or a.file):
        parser.error("one of --url or --file is required")

    base = PRESETS[a.preset] if a.preset else MagnifyParams()
    params = dataclasses.replace(base, **{k: getattr(a, k) for k in OVERRIDES
                                          if getattr(a, k) is not None})
    t0 = time.perf_counter()
    try:
        src = resolve_source(a.url, a.file)
        out = Path(a.out) if a.out else default_out_path(src, a.preset or params.method)
        result = run_magnify(src, params, out, parse_time(a.start), parse_time(a.end),
                             a.side_by_side, a.max_width, a.face_mask, a.stabilize,
                             ConsoleProgress())
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 2
    print(f"\n{result.describe()}  ({time.perf_counter() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
