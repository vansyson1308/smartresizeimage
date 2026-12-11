"""Re-wrapping raster text layers onto several lines."""

from __future__ import annotations

from PIL import Image, ImageDraw

from backend.app.enums import ElementRole
from backend.app.layout.raster_reflow import _best_breaks, reflow, word_spans
from backend.app.layout.stack import StackLayoutEngine
from backend.app.models import BoundingBox, CompositionResult, DesignElement, LayoutResult
from backend.app.presets import get_preset
from backend.app.service import evaluate_qa
from backend.tools.flat_banner_samples import make_sample

INK = 30  # ink height of the synthetic line


def _line(words: list[int], *, sep_after: int | None = None, mode: str = "RGBA") -> Image.Image:
    """One line of fake type: each word is `n` 6px letters with 2px gaps."""
    letter, kern, space = 6, 2, 12
    width = 8 + sum(n * (letter + kern) for n in words) + space * len(words)
    if sep_after is not None:
        width += 4 + space
    img = Image.new(mode, (width, INK + 10), (0, 0, 0, 0) if mode == "RGBA" else "black")
    d = ImageDraw.Draw(img)
    x = 4
    for i, n in enumerate(words):
        for _ in range(n):
            d.rectangle([x, 5, x + letter - 1, 5 + INK - 1], fill=(255, 255, 255, 255))
            x += letter + kern
        x += space - kern
        if sep_after == i:
            d.rectangle([x, 18, x + 3, 21], fill=(255, 255, 255, 255))
            x += 4 + space
    return img


def test_word_spans_split_on_word_gaps_not_letter_gaps():
    spans = word_spans(_line([3, 5, 2]))
    assert len(spans) == 3
    widths = [b - a for a, b in spans]
    assert widths[1] > widths[0] > widths[2]


def test_word_spans_reject_multiline_opaque_and_single_word():
    two = _line([3, 4])
    stacked = Image.new("RGBA", (two.width, two.height * 2 + 20), (0, 0, 0, 0))
    stacked.alpha_composite(two, (0, 0))
    stacked.alpha_composite(two, (0, two.height + 20))
    assert word_spans(stacked) == []
    assert word_spans(_line([3, 4], mode="RGB")) == []
    assert word_spans(_line([6])) == []
    assert reflow(_line([6]), 2) is None


def test_reflow_stacks_words_and_reports_line_height():
    src = _line([4, 4, 4, 4])
    r = reflow(src, 2)
    assert r is not None and r.lines == 2
    assert r.image.width < 0.6 * src.width
    assert r.image.height > 1.8 * INK
    assert 0.4 < r.line_frac < 0.6
    assert len(word_spans(r.image)) == 0  # now two lines: not reflowable again


def test_break_lands_after_a_phrase_separator():
    # Spans measured from "Up to 70% off · Free shipping nationwide" (32px type).
    spans = [(0, 38), (48, 74), (84, 147), (157, 191), (203, 207),
             (222, 285), (295, 412), (425, 575)]
    assert _best_breaks(spans, 2, 30) == (5,)  # "... off ·" | "Free shipping ..."
    # Without a separator the most balanced break wins.
    plain = [s for i, s in enumerate(spans) if i != 4]
    assert _best_breaks(plain, 2, 30) == (5,)  # "... off Free" | "shipping nationwide"


def test_reflow_never_starts_a_line_with_the_separator():
    r = reflow(_line([4, 4, 4, 4], sep_after=1), 2)
    assert r is not None
    rows = r.image.getchannel("A").point(lambda v: 255 if v > 24 else 0)
    top = rows.crop((0, 0, r.image.width, r.image.height // 2)).getbbox()
    assert top is not None
    # The tiny dot ends the first line, so that line is the two words plus the dot.
    assert top[2] - top[0] > 2 * 4 * 8


def test_skyscraper_headline_is_rewrapped_and_bigger():
    sample = make_sample(0)
    elements = sample.design_elements()
    plain = StackLayoutEngine()
    plain_res = {r.element_id: r for r in plain.calculate(elements, sample.image.size, (160, 600))}
    assert "headline" in plain.last_reflow
    r = plain.last_reflow["headline"]
    assert r.lines >= 2
    assert plain.last_debug.reflowed["headline"] == r.lines
    box = plain_res["headline"].new_bbox
    one_line = elements[[e.id for e in elements].index("headline")].image
    # One line of the reflowed headline is taller than the whole one-line layer
    # would be at that column width.
    assert box.height * r.line_frac > 1.2 * box.width * one_line.height / one_line.width


def test_wide_banner_keeps_type_hierarchy():
    sample = make_sample(0)
    elements = sample.design_elements()
    engine = StackLayoutEngine()
    res = {r.element_id: r for r in engine.calculate(elements, sample.image.size, (1200, 628))}

    def glyph(eid: str) -> float:
        frac = engine.last_reflow[eid].line_frac if eid in engine.last_reflow else 1.0
        return res[eid].new_bbox.height * frac

    if res["subheadline"].visible:
        assert glyph("headline") > glyph("subheadline")


def test_qa_judges_reflowed_text_by_one_line():
    preset = get_preset("iab-wide-skyscraper")
    text = DesignElement(
        "headline", "headline", "pixel", BoundingBox(0, 0, 300, 20),
        image=Image.new("RGBA", (300, 20)), role=ElementRole.HEADLINE,
    )
    box = BoundingBox(10, 10, 140, 24)  # 24px tall block of three 7px lines
    result = CompositionResult(
        image=Image.new("RGB", preset.size),
        layout_results=[LayoutResult("headline", box, 0.4)],
    )
    qa, _ = evaluate_qa(preset, result, [text], "phase21")
    assert qa["small_text"] == []
    result.metadata["reflow"] = {"headline": {"lines": 3, "line_frac": 0.3}}
    qa, warnings = evaluate_qa(preset, result, [text], "phase21")
    assert qa["small_text"] == ["headline"]
    assert qa["reflowed_text"] == {"headline": 3}
    assert any("illegible" in w for w in warnings)
