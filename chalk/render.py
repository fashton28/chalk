"""Draw strokes as pictures, to look at and for handwriting readers to score."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from chalk.ink import Strokes

INK = (31, 41, 55)
_SUPERSAMPLE = 3


def render(strokes: Strokes, zoom: float = 1.5, width: float = 4, border: int = 20, color=INK) -> Image.Image:
    """The ink on white, cropped to it. ``width`` and ``border`` are in page units."""
    if not strokes:
        side = round(4 * border * zoom)
        return Image.new("RGB", (side, side), "white")
    k = zoom * _SUPERSAMPLE
    points = np.concatenate(strokes)
    low, size = points.min(axis=0) - border, np.ptp(points, axis=0) + 2 * border
    image = Image.new("RGB", tuple(int(np.ceil(v * k)) for v in size), "white")
    draw, radius = ImageDraw.Draw(image), width * k / 2
    for stroke in strokes:
        path = [tuple(p) for p in (np.asarray(stroke) - low) * k]
        draw.line(path, fill=color, width=round(2 * radius), joint="curve")
        for x, y in (path[0], path[-1]):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    out = (max(1, image.width // _SUPERSAMPLE), max(1, image.height // _SUPERSAMPLE))
    return image.resize(out, Image.Resampling.LANCZOS)


def side_by_side(rows: list[tuple[Image.Image, Image.Image]], cell: tuple[int, int] = (420, 150)) -> Image.Image:
    """A contact sheet with two columns, each picture shrunk to fit its cell."""
    w, h = cell
    sheet = Image.new("RGB", (2 * w, h * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, pair in enumerate(rows):
        for c, picture in enumerate(pair):
            small = picture.copy()
            small.thumbnail((w - 16, h - 16), Image.Resampling.LANCZOS)
            sheet.paste(small, (c * w + (w - small.width) // 2, r * h + (h - small.height) // 2))
        draw.line((0, (r + 1) * h - 1, 2 * w, (r + 1) * h - 1), fill=(225, 228, 232))
    draw.line((w, 0, w, sheet.height), fill=(225, 228, 232))
    return sheet
