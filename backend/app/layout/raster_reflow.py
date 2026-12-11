"""Re-wrap a rasterised single-line text layer onto several lines.

Text layers are raster (fonts are not re-rendered), so a long one-line
headline in a narrow size (160x600, a 9:16 story) used to be scaled down
until it was barely legible. Words in a rendered line are separated by
columns with no ink that are clearly wider than the gaps between letters,
so the line can be cut at those columns and the words stacked, as a
designer would set a headline in a skyscraper.

Only single-line layers with at least one clear word gap are reflowed;
anything else (multi-line text, a swash or underline running under the
words, a logo) yields no variant and is left untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from PIL import Image

_ALPHA_INK = 24  # alpha above this counts as ink
_WORD_GAP = 0.2  # a word gap is at least this fraction of the ink height
_LEADING = 0.18  # extra space between lines, as a fraction of the line height
_MAX_WORDS = 14  # longer text is body copy: leave it alone


@dataclass(frozen=True)
class Reflow:
    """A reflowed text image and how its lines relate to the original line."""

    image: Image.Image
    lines: int
    line_frac: float  # height of one line / height of the whole image


def _ink(img: Image.Image) -> np.ndarray | None:
    if img.mode not in ("RGBA", "LA"):
        return None  # opaque layers have no alpha to find words in
    a = np.asarray(img.getchannel("A"))
    return a > _ALPHA_INK


def word_spans(img: Image.Image) -> list[tuple[int, int]]:
    """Column spans ``[x0, x1)`` of the words of a single-line text image.

    Returns an empty list when the image is not one line of at least two
    words separated by clear gaps.
    """
    ink = _ink(img)
    if ink is None or not ink.any():
        return []
    rows = np.flatnonzero(ink.any(axis=1))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    ink_h = y1 - y0
    # One line only: no empty band taller than a typical line gap inside the ink.
    row_has = ink[y0:y1].any(axis=1)
    if _longest_run(~row_has) > 0.12 * ink_h:
        return []
    cols = ink[y0:y1].any(axis=0)
    xs = np.flatnonzero(cols)
    x_start, x_end = int(xs[0]), int(xs[-1]) + 1
    min_gap = max(2, round(_WORD_GAP * ink_h))
    spans: list[tuple[int, int]] = []
    start = x_start
    x = x_start
    while x < x_end:
        if cols[x]:
            x += 1
            continue
        g0 = x
        while x < x_end and not cols[x]:
            x += 1
        if x - g0 >= min_gap:
            spans.append((start, g0))
            start = x
    spans.append((start, x_end))
    if len(spans) < 2 or len(spans) > _MAX_WORDS:
        return []
    return spans


def _longest_run(mask: np.ndarray) -> int:
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def _best_breaks(
    spans: list[tuple[int, int]], lines: int, ink_h: int
) -> tuple[int, ...] | None:
    """Word indices where new lines start, keeping the widest line short.

    A narrow mark between words ("·", "|", "-") is a phrase separator: a line
    may end with it but never start with it, and a break right after it is
    preferred ("Up to 70% off · | Free shipping" rather than "... · Free |
    shipping").
    """
    n = len(spans)
    if lines < 2 or lines > n:
        return None
    sep = [(b - a) <= 0.3 * ink_h for a, b in spans]
    best: tuple[tuple[float, int], tuple[int, ...]] | None = None
    for cut in combinations(range(1, n), lines - 1):
        if any(sep[c] for c in cut):
            continue
        bounds = (0, *cut, n)
        widths = [spans[bounds[i + 1] - 1][1] - spans[bounds[i]][0] for i in range(lines)]
        bonus = 0.72 ** sum(1 for c in cut if sep[c - 1])
        # Widest line first; then prefer a shorter last line (classic headline shape).
        key = (max(widths) * bonus, -widths[0])
        if best is None or key < best[0]:
            best = (key, cut)
    return best[1] if best else None


def reflow(img: Image.Image, lines: int, align: str = "center") -> Reflow | None:
    """Stack the words of a one-line text image onto ``lines`` lines."""
    spans = word_spans(img)
    if not spans:
        return None
    rgba = img.convert("RGBA")
    ink = _ink(rgba)
    assert ink is not None
    rows = np.flatnonzero(ink.any(axis=1))
    ink_h = int(rows[-1]) + 1 - int(rows[0])
    cut = _best_breaks(spans, lines, ink_h)
    if cut is None:
        return None
    # Keep the layer's full height and cut in the middle of each word gap, so
    # soft edges (shadow, glow, stroke) stay with their word.
    line_h = rgba.height
    lead = round(_LEADING * ink_h) - (line_h - ink_h)
    bounds = (0, *cut, len(spans))
    pieces = []
    for i in range(lines):
        a, b = bounds[i], bounds[i + 1] - 1
        left = spans[a][0] - (spans[a - 1][1] if a > 0 else 0)
        right = (spans[b + 1][0] if b < len(spans) - 1 else rgba.width) - spans[b][1]
        # The same margin on both sides, so centred lines are centred on their ink.
        pad = min(left // 2 if a > 0 else left, right // 2 if b < len(spans) - 1 else right, ink_h)
        pieces.append(rgba.crop((spans[a][0] - pad, 0, spans[b][1] + pad, line_h)))
    width = max(p.width for p in pieces)
    height = lines * line_h + (lines - 1) * lead
    out = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    y = 0
    for p in pieces:
        if align == "left":
            x = 0
        elif align == "right":
            x = width - p.width
        else:
            x = (width - p.width) // 2
        out.alpha_composite(p, (x, y))
        y += line_h + lead
    return Reflow(out, lines, line_h / height)
