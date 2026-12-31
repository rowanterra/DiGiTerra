"""Draw the application icon: the axe logo in white on the green contour map of the banner.

The contour lines are a square part of the map that scripts/make_doc_banner.py draws, and the
axe is static/Terra_Axe_Logo.png. The strokes of the axe are too thin to
read at 64 pixels and below, so those sizes have wider strokes and a map with fewer, wider lines.
Below 40 pixels the ground is plain green.

Usage:
    MPLBACKEND=Agg python scripts/make_app_icon.py [--out FOLDER]
"""

from __future__ import annotations

import argparse
import os
import sys
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import make_doc_banner as banner  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

SIDE = 1024
CORNER = 0.22  # corner radius, as a share of the side
WHITE = (255, 255, 255)
GREEN = tuple(int(banner.BACKGROUND[i : i + 2], 16) for i in (1, 3, 5))
MAP_LEFT = 0.27  # left edge of the square part of the banner, as a share of its width
LARGEST_BOLD = 64  # largest size with wider strokes
SMALLEST_MAP = 40  # smallest size with contour lines
MAC_MARGIN = 100 / 1024  # empty border of a macOS icon
WINDOWS_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
MAC_SIZES = (32, 64, 128, 256, 512, 1024)
PNG_SIZES = (32, 48, 64, 128, 256)  # for Linux and the browser tab


@lru_cache
def surface() -> np.ndarray:
    return banner.surface()


@lru_cache
def ground(levels: int, width: float, side: int = SIDE) -> Image.Image:
    """The square part of the banner's contour map. width is the width of a line in points."""
    z = surface()
    left = int(MAP_LEFT * z.shape[1])
    part = z[:, left : left + z.shape[0]]
    fig = plt.figure(figsize=(side / 100, side / 100), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.contour(part, levels=np.linspace(z.min(), z.max(), levels), colors=banner.LINE, linewidths=width)
    ax.set_axis_off()
    fig.patch.set_facecolor(banner.BACKGROUND)
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    plt.close(fig)
    return image


def axe() -> Image.Image:
    """The strokes of the logo, as a mask cut to the drawing."""
    mask = Image.open(os.path.join(ROOT, "static", "Terra_Axe_Logo.png")).convert("RGBA").getchannel("A")
    return mask.crop(mask.getbbox())


def body(strokes: Image.Image, reach: int) -> Image.Image:
    """The strokes, the areas that they enclose, and a border of reach pixels, so no contour line crosses the axe."""
    wide = strokes.point(lambda v: 255 if v > 100 else 0).filter(ImageFilter.MaxFilter(2 * reach + 1))
    outside = wide.copy()
    ImageDraw.floodfill(outside, (0, 0), 128)
    return outside.point(lambda v: 0 if v == 128 else 255).filter(ImageFilter.GaussianBlur(2))


def drawing(image: Image.Image, mark: Image.Image, thicker: int = 1) -> Image.Image:
    """The mark in white in the middle of the ground image."""
    layer = Image.new("L", image.size)
    layer.paste(mark, ((image.width - mark.width) // 2, (image.height - mark.height) // 2))
    layer = layer.filter(ImageFilter.MaxFilter(thicker))
    out = image.copy()
    out.paste(GREEN, mask=body(layer, 12))
    out.paste(WHITE, mask=layer)
    return out


@lru_cache
def icon(size: int) -> Image.Image:
    """The square drawing for one size of the icon."""
    bold = size <= LARGEST_BOLD
    mark = axe()
    height = int(SIDE * (0.84 if bold else 0.80))
    mark = mark.resize((round(mark.width * height / mark.height), height), Image.Resampling.LANCZOS)
    if not bold:
        return drawing(ground(26, 2.6), mark)
    image = ground(13, 9) if size >= SMALLEST_MAP else Image.new("RGB", (SIDE, SIDE), GREEN)
    return drawing(image, mark, 9 if size >= SMALLEST_MAP else 17 if size >= 24 else 25)


def rounded(image: Image.Image, margin: float = 0.0) -> Image.Image:
    """The drawing with round corners. margin is the empty border, as a share of the side, that macOS icons have."""
    side = image.width
    inner = round(side * (1 - 2 * margin))
    mask = Image.new("L", (inner * 4, inner * 4))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, inner * 4 - 1, inner * 4 - 1), round(inner * 4 * CORNER), fill=255)
    out = Image.new("RGBA", (side, side))
    tile = image.resize((inner, inner), Image.Resampling.LANCZOS).convert("RGBA")
    tile.putalpha(mask.resize((inner, inner), Image.Resampling.LANCZOS))
    out.paste(tile, ((side - inner) // 2,) * 2)
    return out


def at_size(size: int, margin: float = 0.0) -> Image.Image:
    """The icon at one size, with the drawing that reads at that size."""
    return rounded(icon(size), margin).resize((size, size), Image.Resampling.LANCZOS)


def write(out: str) -> list[str]:
    """Write the icon files of the three systems under out, in its static folder."""
    folder = os.path.join(out, "static")
    os.makedirs(folder, exist_ok=True)
    ico = os.path.join(folder, "Terra_Axe_Logo.ico")
    windows = [at_size(size) for size in WINDOWS_SIZES]
    windows[-1].save(ico, sizes=[(size, size) for size in WINDOWS_SIZES], append_images=windows[:-1])
    icns = os.path.join(folder, "Terra_Axe_Logo.icns")
    mac = [at_size(size, MAC_MARGIN) for size in MAC_SIZES]
    mac[-1].save(icns, append_images=mac[:-1])
    files = [ico, icns]
    for size in PNG_SIZES:
        files.append(os.path.join(folder, f"app_icon_{size}.png"))
        windows[WINDOWS_SIZES.index(size)].save(files[-1], optimize=True)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=ROOT, help="folder that gets static/ (default: the repository)")
    for path in write(parser.parse_args().out):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
