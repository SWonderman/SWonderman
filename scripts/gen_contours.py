import math
import sys

import numpy as np
from opensimplex import OpenSimplex

# Layout
COLS, ROWS = 96, 19
FONT_PX = 12
CHAR_W = FONT_PX * 0.6  # typical monospace advance
LINE_H = FONT_PX * 1.3
PAD = 8

# Animation
FRAMES = 90
DURATION_S = 18.0  # one full loop
TIME_RADIUS = 0.38  # how far the field travels per loop

# Field
SEED = 7
SCALE = 0.055  # spatial frequency (in physical char units)
BANDS = 6  # number of contour levels across [0, 1]
HILL_AMP = 0.9
HILL_RX, HILL_RY = 30.0, 13.0  # hill radius in char widths
NOISE_AMP = 0.42
NAME = "Szymon Witt"
TAGLINE = "I write code, and if not I at least read it"

THEMES = {
    "light": {
        "line": "#afb8c1",
        "major": "#6e7781",
        "name": "#1f2328",
        "tag": "#59636e",
    },
    "dark": {
        "line": "#30363d",
        "major": "#6e7681",
        "name": "#e6edf3",
        "tag": "#9198a1",
    },
}

# corner bits: tl=8 tr=4 br=2 bl=1 ; glyph follows the line through the cell (y down)
CASE_GLYPH = {
    0b1000: "/",
    0b0111: "/",  # top-left corner cut
    0b0100: "\\",
    0b1011: "\\",  # top-right
    0b0001: "\\",
    0b1110: "\\",  # bottom-left
    0b0010: "/",
    0b1101: "/",  # bottom-right
    0b1100: "-",
    0b0011: "-",  # horizontal split
    0b1001: "|",
    0b0110: "|",  # vertical split
    0b1010: "-",
    0b0101: "-",  # saddles
    0b0000: "-",
    0b1111: "-",  # several levels in one cell
}


def build_field(gen: OpenSimplex, t: float) -> np.ndarray:
    a = 2 * math.pi * t
    zu, zw = TIME_RADIUS * math.cos(a), TIME_RADIUS * math.sin(a)
    f = np.empty((ROWS + 1, COLS + 1))  # values at cell corners
    cx, cy = COLS / 2, ROWS / 2
    for y in range(ROWS + 1):
        py = y * (LINE_H / CHAR_W)  # physical units = char widths
        for x in range(COLS + 1):
            n = gen.noise4(x * SCALE, py * SCALE, zu, zw)
            n2 = gen.noise4(x * SCALE * 2.1 + 31, py * SCALE * 2.1, zu * 1.4, zw * 1.4)
            dx, dy = (x - cx) / HILL_RX, (py - cy * LINE_H / CHAR_W) / HILL_RY
            hill = HILL_AMP * math.exp(-(dx * dx + dy * dy))
            f[y, x] = 0.5 + NOISE_AMP * (0.75 * n + 0.25 * n2) + hill
    return f


def frame_cells(f: np.ndarray, clear: set) -> list:
    """Marching squares: pick a glyph from which corners sit above the contour level."""
    rows = []
    for y in range(ROWS):
        row = []
        for x in range(COLS):
            if (x, y) in clear:
                row.append((" ", None))
                continue
            tl, tr, bl, br = f[y, x], f[y, x + 1], f[y + 1, x], f[y + 1, x + 1]
            lo, hi = (
                math.floor(min(tl, tr, bl, br) * BANDS),
                math.floor(max(tl, tr, bl, br) * BANDS),
            )
            if lo == hi:
                row.append((" ", None))
                continue
            lvl = (lo + 1) / BANDS  # lowest level crossing this cell
            case = (tl > lvl) << 3 | (tr > lvl) << 2 | (br > lvl) << 1 | (bl > lvl)
            row.append((CASE_GLYPH[case], "m" if (lo + 1) % 3 == 0 else "l"))
        rows.append(row)
    return rows


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def row_text(row, y_px: float) -> str:
    parts, cur, buf = [], None, ""
    for ch, cls in row:
        key = cls if ch.strip() else None
        if key != cur and buf:
            parts.append(
                f'<tspan class="{cur}">{esc(buf)}</tspan>' if cur else esc(buf)
            )
            buf = ""
        cur = key
        buf += ch
    if buf:  # flush the last run, trailing spaces included,
        parts.append(f'<tspan class="{cur}">{esc(buf)}</tspan>' if cur else esc(buf))
    body = "".join(parts)  # so textLength spans exactly COLS cells
    if not body.strip():
        return ""
    width = COLS * CHAR_W
    return (
        f'<text x="{PAD}" y="{y_px:.1f}" textLength="{width:.1f}" '
        f'lengthAdjust="spacing">{body}</text>'
    )


def main(theme_name: str, out_path: str) -> None:
    th = THEMES[theme_name]
    gen = OpenSimplex(SEED)

    # clearing around the name + tagline (rows mid-1 .. mid+1)
    mid = ROWS // 2
    span = max(len(NAME), len(TAGLINE)) + 6
    x0 = (COLS - span) // 2
    rx, ry = span / 2 + 1, 2.6  # elliptical clearing (in cells)
    clear = {
        (x, y)
        for y in range(ROWS)
        for x in range(COLS)
        if ((x + 0.5 - COLS / 2) / rx) ** 2 + ((y + 0.5 - (mid + 0.6)) / ry) ** 2 < 1
    }

    w = COLS * CHAR_W + 2 * PAD
    h = ROWS * LINE_H + 2 * PAD
    step = 100.0 / FRAMES
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}" '
        f'width="{w:.0f}" height="{h:.0f}" role="img" aria-label="{esc(NAME)}">',
        "<style>",
        f"text{{font:{FONT_PX}px ui-monospace,SFMono-Regular,Menlo,Consolas,'Liberation Mono',monospace;"
        "white-space:pre}",
        f".l{{fill:{th['line']}}}.m{{fill:{th['major']}}}",
        f".f{{visibility:hidden;animation:k {DURATION_S}s step-end infinite}}",
        f"@keyframes k{{0%{{visibility:visible}}{step:.4f}%{{visibility:hidden}}}}",
        f".n{{fill:{th['name']};font-weight:600;font-size:{FONT_PX + 3}px;letter-spacing:.08em}}",
        f".t{{fill:{th['tag']}}}",
        "@media (prefers-reduced-motion:reduce){.f{animation:none}.f0{visibility:visible}}",
        "</style>",
    ]
    for i in range(FRAMES):
        rows = frame_cells(build_field(gen, i / FRAMES), clear)
        delay = i * DURATION_S / FRAMES
        out.append(f'<g class="f f{i}" style="animation-delay:{delay:.3f}s">')
        for y, row in enumerate(rows):
            t = row_text(row, PAD + (y + 0.8) * LINE_H)
            if t:
                out.append(t)
        out.append("</g>")
    cx = w / 2
    out.append(
        f'<text class="n" x="{cx:.1f}" y="{PAD + (mid + 0.6) * LINE_H:.1f}" '
        f'text-anchor="middle">{esc(NAME)}</text>'
    )
    out.append(
        f'<text class="t" x="{cx:.1f}" y="{PAD + (mid + 1.75) * LINE_H:.1f}" '
        f'text-anchor="middle">{esc(TAGLINE)}</text>'
    )
    out.append("</svg>")
    with open(out_path, "w") as fh:
        fh.write("\n".join(out))


if __name__ == "__main__":
    theme = sys.argv[1] if len(sys.argv) > 1 else "light"
    main(theme, sys.argv[2] if len(sys.argv) > 2 else f"header-{theme}.svg")
