"""Console progress bar shared by the command-line tools."""

from __future__ import annotations

import sys
import time


class ConsoleProgress:
    """`(fraction, message)` progress callback that redraws one line, at most every 0.5 s
    (immediately when the stage message changes or the task finishes)."""

    def __init__(self) -> None:
        self._last = 0.0
        self._msg = ""

    def __call__(self, frac: float, msg: str) -> None:
        now = time.monotonic()
        if now - self._last < 0.5 and frac < 1.0 and msg[:12] == self._msg[:12]:
            return
        self._last, self._msg = now, msg
        bar = "#" * int(frac * 30)
        sys.stdout.write(f"\r[{bar:<30}] {frac * 100:5.1f}%  {msg[:70]:<70}")
        sys.stdout.flush()
