"""VideoHR command-line interface.

Examples
--------
python analyze.py --file "video.mp4" --start 1:00 --end 3:00
python analyze.py --url "https://www.youtube.com/watch?v=..." --method chrom
"""

from __future__ import annotations

import argparse
import sys

from vhr.config import METHODS, OUTPUT_DIR, AnalysisConfig, parse_time
from vhr.console import ConsoleProgress


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Estimate heart rate (rPPG), signal confidence and a physiological arousal "
                    "index from a face video. NOT a lie detector.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="YouTube (or other yt-dlp supported) URL")
    src.add_argument("--file", help="Path to a local video file")
    p.add_argument("--start", help="Clip start: seconds, mm:ss or hh:mm:ss")
    p.add_argument("--end", help="Clip end: seconds, mm:ss or hh:mm:ss")
    p.add_argument("--method", choices=METHODS, default="pos", help="rPPG method (default: pos)")
    p.add_argument("--window", type=float, default=10.0, help="Spectral window in seconds (default 10)")
    p.add_argument("--analysis-width", type=int, default=640,
                   help="Downscale frames to this width for face analysis (default 640)")
    p.add_argument("--output-width", type=int, default=None,
                   help="Width of annotated output video (default: source width)")
    p.add_argument("--no-video", action="store_true", help="Skip annotated video (summary only)")
    p.add_argument("--no-blinks", action="store_true", help="Disable blink analysis")
    p.add_argument("--out", default=str(OUTPUT_DIR), help="Output root folder (default: output/)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = AnalysisConfig(
            url=args.url, file=args.file,
            start=parse_time(args.start), end=parse_time(args.end),
            method=args.method, window_s=args.window,
            analysis_width=args.analysis_width, output_width=args.output_width,
            render_video=not args.no_video, blinks=not args.no_blinks, out_dir=args.out,
        )
        from vhr.pipeline import run  # heavy imports after argument validation
        result = run(cfg, ConsoleProgress())
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 2
    print("\n")
    print(result.summary_md)
    print(f"\nOutputs in: {result.out_dir}")
    for name, path in result.files.items():
        print(f"  {name:5s} {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
