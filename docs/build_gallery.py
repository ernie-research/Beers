"""Build the clickable teaser mosaic on the project page.

Reads the teaser layout from Case集处理/teaser/make_teaser_wide_more.py (the
script that produced Fig. 1 of the paper) and writes:
  docs/static/cases/thumb/<case>.webp  tile crops, as they appear in the teaser
  docs/static/cases/full/<case>.webp   full-resolution originals (WebP q92)
and the tile markup between the CASE-MOSAIC markers in docs/index.html.

Run from anywhere:  python docs/build_gallery.py
"""
import importlib.util
import os
import re
from html import escape
from pathlib import Path

from PIL import Image

DOCS = Path(__file__).resolve().parent
LAYOUT_SCRIPT = Path("/root/paddlejob/gpfsspace/Case集处理/teaser/make_teaser_wide_more.py")
THUMB_SCALE = 0.6        # thumbnails at 0.6x of the teaser's pixel size (~2x on screen)
FULL_QUALITY = 92

spec = importlib.util.spec_from_file_location("teaser_layout", LAYOUT_SCRIPT)
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)   # defines LAYOUT / BOTTOM_ROW / load / fit; main() is not run


def case_id(name):
    return os.path.splitext(os.path.basename(name))[0]


def source_path(name):
    return name if os.path.isabs(name) else os.path.join(T.SRC, name + ".png")


def tiles():
    """Yield (name, x, y, w, h) in teaser pixels, same arithmetic as the layout script."""
    S, G = T.S, T.G
    W = T.COLS * S + (T.COLS - 1) * G
    grid_h = T.ROWS * S + (T.ROWS - 1) * G
    for name, c, r, cw, rh in T.LAYOUT:
        yield name, c * (S + G), r * (S + G), cw * S + (cw - 1) * G, rh * S + (rh - 1) * G
    n = len(T.BOTTOM_ROW)
    row_h = round((W - (n - 1) * G) / sum(a for _, a in T.BOTTOM_ROW))
    x, y = 0, grid_h + G
    for i, (name, a) in enumerate(T.BOTTOM_ROW):
        w = W - x if i == n - 1 else round(row_h * a)
        yield name, x, y, w, row_h
        x += w + G


def main():
    S, G = T.S, T.G
    W = T.COLS * S + (T.COLS - 1) * G
    all_tiles = list(tiles())
    H = max(y + h for _, _, y, _, h in all_tiles)
    thumb_dir, full_dir = DOCS / "static/cases/thumb", DOCS / "static/cases/full"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    full_dir.mkdir(parents=True, exist_ok=True)

    pct = lambda v, total: f"{100 * v / total:.4f}%"
    items = []
    for name, x, y, w, h in all_tiles:
        cid = case_id(name)
        # T.load applies the layout's manual CROPS (e.g. 0321 -> 16:9), so the enlarged
        # image keeps the same framing as its tile; other cases stay uncropped.
        full = T.load(name)
        full.save(full_dir / f"{cid}.webp", "WEBP", quality=FULL_QUALITY, method=6)
        T.fit(T.load(name), max(1, round(w * THUMB_SCALE)), max(1, round(h * THUMB_SCALE))).save(
            thumb_dir / f"{cid}.webp", "WEBP", quality=85, method=6)
        label = escape(f"{cid} · {full.width}×{full.height}")
        items.append(
            f'  <a class="tile" href="static/cases/full/{cid}.webp" data-caption="{label}" '
            f'style="left:{pct(x, W)};top:{pct(y, H)};width:{pct(w, W)};height:{pct(h, H)}">'
            f'<img src="static/cases/thumb/{cid}.webp" alt="Generated image {escape(cid)}" loading="lazy"></a>')
        print(cid, full.size)

    block = (f'<div class="mosaic" style="aspect-ratio:{W}/{H}">\n' + "\n".join(items) + "\n</div>")
    page = DOCS / "index.html"
    src = page.read_text()
    pattern = re.compile(r"(<!-- CASE-MOSAIC:BEGIN -->).*?(<!-- CASE-MOSAIC:END -->)", re.S)
    if not pattern.search(src):
        raise SystemExit("CASE-MOSAIC markers not found in docs/index.html")
    page.write_text(pattern.sub(lambda m: m.group(1) + "\n" + block + "\n  " + m.group(2), src, count=1))
    print(f"{len(items)} tiles, mosaic {W}x{H}")


if __name__ == "__main__":
    main()
