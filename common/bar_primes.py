"""Optical alignment of prime marks in Figures 4, S4, S5 and S6."""

from functools import wraps
from unittest.mock import patch

from matplotlib.mathtext import MathTextParser


class _BarFonts(MathTextParser._font_type_mapping["custom"]):
    """Retain the original MathText layout, moving only the printed prime."""

    def render_glyph(self, output, ox, oy, font, font_class, sym, fontsize, dpi):
        super().render_glyph(output, ox, oy, font, font_class, sym, fontsize, dpi)
        x, y, glyph = output.glyphs[-1]
        if glyph.num != ord("′") or len(output.glyphs) < 2:
            return

        # Leave clearance above italic T. Lowercase u and v have a shorter stem than T and HADV.
        letter = chr(output.glyphs[-2][2].num)
        shift_pt = {"u": 3.72, "v": 3.72, "T": 2.16, "V": 2.52}.get(letter, 0)
        shift = shift_pt * dpi / 72

        # Matplotlib 3.10 uses the bearing for PNG and the offset for PDF.
        # Leave the bounding box, advance width and all other glyphs intact.
        metrics = glyph.metrics._replace(iceberg=glyph.metrics.iceberg - shift)
        output.glyphs[-1] = x, y, glyph._replace(metrics=metrics, offset=glyph.offset - shift)


def align_bar_primes(plot):
    """Limit the font adjustment to this bar plot and its two exports."""

    @wraps(plot)
    def draw(*args, **kwargs):
        with patch.dict(MathTextParser._font_type_mapping, custom=_BarFonts):
            MathTextParser._parse_cached.cache_clear()
            try:
                return plot(*args, **kwargs)
            finally:
                MathTextParser._parse_cached.cache_clear()

    return draw
