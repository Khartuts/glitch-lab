"""Line Art effects: images rebuilt from lines.

* Scanline Relief -- the look of analogue scan-line video synthesizers (the
  Rutt-Etra family): stacked lines on black, each lifted by the brightness (or
  AI depth) underneath it, so shapes rise out of the lines like a relief.
* Topographic Contours -- iso-lines of brightness or depth, like a map.
* Engraving -- banknote-style parallel lines that swell in the shadows.
* Radial Rings -- concentric ripples pushed around by the picture.
* Flow Lines -- streamlines that follow (or cross) the shapes of the picture.

Every effect shares the same stroke styles (thickness by brightness, dashes,
dots), glitches (dropped lines, broken lines, RGB split) and colouring.

Lengths are fractions of the image height.  The contour, ring, engraving and
flow effects trace their lines on a fixed analysis grid and draw them at the
render resolution, so the reduced preview and the full-resolution export show
the same lines in the same places.  Random choices come from fixed-size
tables indexed by stable line ids, never from the pixel count.
"""

from __future__ import annotations

import functools
import math

import cv2
import numpy as np

from ..ops import luminance
from ..params import COLOR, POINTS, Param, bparam, cparam, fparam, iparam
from .base import Effect, register

CAT = "Line Art"
ANALYSIS = 1280        # long side of the grid the traced effects work on
FLOW_RES = 512         # long side of the flow-direction field
SHIFT = 3              # fixed-point bits for sub-pixel drawing
MUL = float(1 << SHIFT)
TOP_BOOST = 0.7         # Scanline Relief: extra weight of the cell-sized detail band

GRADIENTS = {
    "ice": ("Ice", ["#1b2a4a", "#3d7cc9", "#9fd8ff", "#ffffff"]),
    "acid": ("Acid", ["#20003a", "#ff00c8", "#00f0ff", "#d4ff00"]),
    "heat": ("Heat", ["#140008", "#8a0f2a", "#ff6a00", "#fff4c2"]),
    "synth": ("Synthwave", ["#12002e", "#7b2cff", "#ff2fa8", "#ffd36e"]),
    "map": ("Map", ["#1d3b2a", "#5f8a3a", "#d9c27a", "#f4efe2"]),
}
SOURCES = (("luma", "Brightness"), ("inverse", "Inverted brightness"), ("edges", "Edges"),
           ("depth", "AI depth (Depth Anything, optional)"))
STROKES = (("solid", "Solid"), ("dashed", "Dashes"), ("dotted", "Dots"))
COLOURS = (("photo", "Photo colours"), ("white", "White"), ("height", "Height gradient"),
           ("custom", "Custom colour"))
BACKGROUNDS = (("black", "Black"), ("photo", "Dimmed photo"), ("colour", "Colour"),
               ("transparent", "Transparent"))


# ------------------------------------------------------------------ small helpers
def _hex(c: str) -> np.ndarray:
    from ..params import color_to_rgb  # noqa: PLC0415

    return np.float32(color_to_rgb(c))


def _gradient(t: np.ndarray, stops: list[str]) -> np.ndarray:
    cols = np.array([_hex(s) for s in stops], np.float32)
    xp = np.linspace(0, 1, len(stops))
    t = np.clip(t, 0, 1)
    return np.stack([np.interp(t, xp, cols[:, c]) for c in range(3)], -1).astype(np.float32)


def _resize_long(a: np.ndarray, long_side: int) -> np.ndarray:
    h, w = a.shape[:2]
    s = long_side / float(max(h, w))
    nw, nh = max(8, int(round(w * s))), max(8, int(round(h * s)))
    if (nw, nh) == (w, h):
        return a
    return cv2.resize(a, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def _bilinear(f: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = f.shape[:2]
    x = np.clip(x, 0.0, w - 1.001)
    y = np.clip(y, 0.0, h - 1.001)
    x0 = x.astype(np.int32)
    y0 = y.astype(np.int32)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    if f.ndim == 3:
        fx, fy = fx[:, None], fy[:, None]
    top = f[y0, x0] * (1 - fx) + f[y0, x0 + 1] * fx
    bot = f[y0 + 1, x0] * (1 - fx) + f[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bot * fy


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur; wide blurs run on a reduced copy (same look, a fraction of the time)."""
    if sigma < 0.4:
        return a
    f = int(sigma / 3.0)
    h, w = a.shape[:2]
    if f < 2 or min(h, w) // f < 8:
        return cv2.GaussianBlur(a, (0, 0), sigma)
    small = cv2.resize(a, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), math.sqrt(max(0.25, (sigma / f) ** 2 - 0.25)))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _arclen(pts: np.ndarray) -> np.ndarray:
    if len(pts) < 2:
        return np.zeros(len(pts), np.float32)
    d = np.hypot(*np.diff(pts, axis=0).T)
    return np.concatenate([[0.0], np.cumsum(d)]).astype(np.float32)


def _smooth1d(a: np.ndarray, sigma: float) -> np.ndarray:
    if len(a) < 3 or sigma <= 0:
        return a
    return cv2.GaussianBlur(np.ascontiguousarray(a, np.float32).reshape(1, -1), (0, 0), sigma,
                            borderType=cv2.BORDER_REPLICATE)[0]


def _resample(pts: np.ndarray, step: float, *vals: np.ndarray):
    """Points every ``step`` pixels along the polyline (values interpolated alongside)."""
    s = _arclen(pts)
    total = float(s[-1]) if len(s) else 0.0
    n = int(min(200000, max(2, math.ceil(total / step) + 1)))
    if total <= 0 or n == len(pts):
        return (pts, *vals)
    t = np.linspace(0.0, total, n, dtype=np.float32)
    out = np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], -1).astype(np.float32)
    return (out, *[np.interp(t, s, v).astype(np.float32) for v in vals])


def _thick_mult(lum: np.ndarray, k: float) -> np.ndarray:
    """Thickness by brightness: k > 0 thickens bright areas, k < 0 dark areas (0.12x .. 3x)."""
    if k == 0:
        return np.ones_like(lum, dtype=np.float32)
    t = np.clip(lum if k > 0 else 1.0 - lum, 0.0, 1.0)
    m = 0.12 + 2.88 * np.power(t, 1.3)
    return (1.0 + abs(k) * (m - 1.0)).astype(np.float32)


def _height_base(img: np.ndarray, p: dict, ctx) -> np.ndarray:
    """0..1 raw height source at the resolution of ``img`` (before smoothing and threshold)."""
    h, w = img.shape[:2]
    L = float(max(h, w))
    lum = luminance(img).astype(np.float32)
    src = p["source"]
    if src == "depth":
        from ...ai import analysis  # noqa: PLC0415 - optional, cached inference

        d = analysis.robust_normalise(analysis.depth(ctx, img))
        return cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    if src == "edges":
        g = cv2.GaussianBlur(lum, (0, 0), max(0.6, 0.002 * L))
        gy, gx = np.gradient(g)
        m = np.sqrt(gx * gx + gy * gy)
        return np.clip(m / (np.percentile(m, 99) + 1e-6), 0, 1).astype(np.float32)
    return (1.0 - lum if src == "inverse" else lum).astype(np.float32)


def height_field(img: np.ndarray, p: dict, ctx) -> np.ndarray:
    """0..1 relief height at the resolution of ``img`` (the traced effects, which work on a fixed grid)."""
    L = float(max(img.shape[:2]))
    base = _height_base(img, p, ctx)
    smooth = _blur(base, p["smooth"] * L)
    if p.get("detail", 0.0) > 0:  # jagged detail (eyes, hair), band-limited relative to the image size
        fine = cv2.GaussianBlur(base, (0, 0), max(0.5, 0.0011 * L)) - cv2.GaussianBlur(base, (0, 0), max(0.6, 0.004 * L))
        smooth = smooth + fine * p["detail"] * 2.0
    thr = p.get("threshold", 0.0)
    return np.clip((smooth - thr) / max(1e-3, 1.0 - thr), 0, 1).astype(np.float32)


class _Relief:
    """Scanline Relief height along the lines.

    The smooth part ``S`` lives at render resolution.  The jagged detail ``F`` lives on a grid with one cell per
    ``grain`` of the image height, every cell sharp, like a photo of that size drawn pixel by pixel; the lines get a
    corner exactly at every cell, so the spikes keep their width and their tips in the preview and the export.
    """

    def __init__(self, S: np.ndarray, F: np.ndarray | None, thr: float):
        self.S, self.F, self.thr = S, F, thr

    @classmethod
    def build(cls, img: np.ndarray, p: dict, ctx) -> "_Relief":
        h, w = img.shape[:2]
        L = float(max(h, w))
        base = _height_base(img, p, ctx)
        S = _blur(base, p["smooth"] * L).astype(np.float32)
        F = None
        if p["detail"] > 0:
            gh = max(8, int(round(1.0 / p["grain"])))
            if gh >= h:  # an image smaller than the grid: every pixel is a cell
                g = base
            else:
                g = cv2.resize(base, (max(8, int(round(w * gh / float(h)))), gh), interpolation=cv2.INTER_AREA)
            # the finest band is lifted: cells averaged from a bigger picture are calmer than single pixels
            F = (g - cv2.GaussianBlur(g, (0, 0), max(0.6, 0.004 * max(g.shape)))
                 + TOP_BOOST * (g - cv2.GaussianBlur(g, (0, 0), 0.7))) * (p["detail"] * 2.0)
        return cls(S, F.astype(np.float32) if F is not None else None, p["threshold"])

    def T(self) -> "_Relief":
        return _Relief(np.ascontiguousarray(self.S.T), None if self.F is None else np.ascontiguousarray(self.F.T),
                       self.thr)

    def row(self, y: int, shift: float = 0.0):
        """Points along render row ``y``: positions ``X`` (pixel centres plus a corner at every detail cell, the
        cells moved by ``shift`` pixels for line tearing), source positions ``u`` and heights."""
        h, w = self.S.shape
        xs = np.arange(w, dtype=np.float64)
        X = xs
        if self.F is not None and self.F.shape[1] < w:
            gw = self.F.shape[1]
            gx = (np.arange(gw) + 0.5) * (w / gw) - 0.5          # cell centres in pixel coordinates
            cx = gx + shift
            cx = cx[(cx > 0) & (cx < w - 1) & (np.abs(cx - np.rint(cx)) > 0.05)]
            X = np.union1d(xs, cx)
        u = np.clip(X - shift, 0.0, w - 1.0)
        v = np.interp(u, xs, self.S[y])
        if self.F is not None:
            gh, gw = self.F.shape
            r = int(np.clip(np.floor((y + 0.5) * gh / h), 0, gh - 1))
            gx = (np.arange(gw) + 0.5) * (w / gw) - 0.5
            v = v + np.interp(u, gx, self.F[r])
        hv = np.clip((v - self.thr) / max(1e-3, 1.0 - self.thr), 0, 1).astype(np.float32)
        return X.astype(np.float32), u, hv


# ------------------------------------------------------------------ shared parameters
def _stroke_params(thickness=0.0016, thick_by=0.0, stroke="solid", dash=0.012, hi=0.012) -> tuple:
    return (
        fparam("thickness", "Line thickness", thickness, 0.0003, hi, decimals=4, group="Lines",
               tooltip="Line width as a fraction of the image height."),
        fparam("thick_by", "Brightness → thickness", thick_by, -1.0, 1.0, group="Lines",
               tooltip="Thickness by brightness: positive values draw thicker lines where the picture is bright, "
                       "negative values where it is dark (engraving)."),
        cparam("stroke", "Stroke", stroke, STROKES, group="Lines"),
        fparam("dash", "Dash / dot spacing", dash, 0.002, 0.08, decimals=4, group="Lines",
               show_if=("stroke", ("dashed", "dotted")), tooltip="Repeat length along the line (fraction of height)."),
        fparam("dash_fill", "Dash length", 0.6, 0.1, 0.95, group="Lines", show_if=("stroke", ("dashed",)),
               tooltip="Part of each repeat that is drawn."),
    )


def _glitch_params() -> tuple:
    return (
        fparam("drop_lines", "Dropped lines", 0.0, 0.0, 1.0, group="Glitch",
               tooltip="Whole lines that go missing, like a lost signal."),
        fparam("breaks", "Broken lines", 0.0, 0.0, 1.0, group="Glitch", tooltip="Gaps torn into the lines."),
        fparam("rgb_split", "RGB split", 0.0, 0.0, 0.03, decimals=4, group="Glitch",
               tooltip="Red and cyan copies of the lines pushed apart (fraction of the image height)."),
    )


def _colour_params(colour="photo", brightness=1.35, fade=0.6, glow=0.25, background="black",
                   bg_colour="#05060a", line_colour="#e8f4ff", gradient="ice") -> tuple:
    return (
        cparam("colour", "Line colour", colour, COLOURS, group="Colour"),
        Param("line_colour", "Custom colour", COLOR, line_colour, group="Colour", show_if=("colour", ("custom",))),
        cparam("gradient", "Gradient", gradient, tuple((k, v[0]) for k, v in GRADIENTS.items()), group="Colour",
               show_if=("colour", ("height",))),
        fparam("brightness", "Line brightness", brightness, 0.2, 3.0, group="Colour"),
        fparam("fade", "Fade with tone", fade, 0.0, 1.0, group="Colour",
               tooltip="Lines fade where the picture is dark (on a light background: where it is bright)."),
        fparam("glow", "Glow", glow, 0.0, 1.5, group="Colour"),
        cparam("background", "Background", background, BACKGROUNDS, group="Colour"),
        Param("bg_colour", "Background colour", COLOR, bg_colour, group="Colour",
              show_if=("background", ("colour",))),
        fparam("bg_dim", "Photo dimming", 0.85, 0.0, 1.0, group="Colour", show_if=("background", ("photo",))),
    )


# ------------------------------------------------------------------ stroke styling
class _Style:
    """Per-render stroke styling shared by every Line Art effect (lengths in render pixels)."""

    def __init__(self, p: dict, rng: np.random.Generator, h: int):
        self.h = float(h)
        self.base = p["thickness"] * h
        self.k = p["thick_by"]
        self.stroke = p["stroke"]
        self.period = max(1.0, p["dash"] * h)
        self.fill = p["dash_fill"]
        self.drop = p["drop_lines"]
        self.breaks = p["breaks"]
        # fixed-size tables: the draw count never depends on parameters or resolution
        self.drop_t = rng.random(4096)
        self.offs = rng.random(4096)
        self.brk = rng.random((512, 64)).astype(np.float32)
        self.fine = self.stroke != "solid" or self.breaks > 0
        self.step = float(np.clip(self.period / 8.0, 0.6, 1.5))

    def dropped(self, lid: int) -> bool:
        return self.drop > 0 and self.drop_t[lid % 4096] < self.drop * 0.85

    def thickness(self, lum: np.ndarray) -> np.ndarray:
        return self.base * _thick_mult(lum, self.k)

    def _noise(self, s: np.ndarray, lid: int) -> np.ndarray:
        u = s / self.h * 9.0                       # value noise, 9 knots per image height
        row = self.brk[lid % 512]
        i0 = np.floor(u).astype(np.int64)
        f = u - i0
        f = f * f * (3 - 2 * f)
        return row[i0 % 64] * (1 - f) + row[(i0 + 1) % 64] * f

    def _unbroken(self, s: np.ndarray, lid: int) -> np.ndarray:
        if self.breaks <= 0:
            return np.ones(len(s), bool)
        return self._noise(s, lid) >= self.breaks * 0.7

    def intervals(self, s: np.ndarray, lid: int):
        """Drawn stretches ``[(start, end, cut_start, cut_end)]`` of a line (arc lengths ``s``); None = all."""
        if self.breaks <= 0 and self.stroke != "dashed":
            return None
        total = float(s[-1]) if len(s) else 0.0
        if self.breaks > 0:
            thr = self.breaks * 0.7
            v = self._noise(s, lid)
            on = v >= thr
            i = np.flatnonzero(on[1:] != on[:-1])
            cross = s[i] + (thr - v[i]) / (v[i + 1] - v[i]) * (s[i + 1] - s[i])
            bounds = np.concatenate([[0.0], cross, [total]])
            first = 0 if on[0] else 1
            spans = np.stack([bounds[first:-1:2], bounds[first + 1::2]], -1) if len(bounds) > first + 1 \
                else np.zeros((0, 2))
        else:
            spans = np.array([[0.0, total]])
        if self.stroke == "dashed":
            off = self.offs[lid % 4096] * self.period
            k = np.arange(0, int(math.ceil((total + off) / self.period)) + 1)
            d0 = k * self.period - off
            dash = np.stack([d0, d0 + self.fill * self.period], -1)
            parts = []
            for a, b in spans:
                lo, hi = np.maximum(dash[:, 0], a), np.minimum(dash[:, 1], b)
                ok = hi > lo
                parts.append(np.stack([lo[ok], hi[ok]], -1))
            spans = np.concatenate(parts) if parts else np.zeros((0, 2))
        return [(float(a), float(b), a > 1e-6, b < total - 1e-6) for a, b in spans if b > a]

    def dots(self, pts: np.ndarray, tp: np.ndarray, s: np.ndarray, lid: int):
        """Dot centres and diameters along a line (diameter grows with the line thickness)."""
        total = float(s[-1]) if len(s) else 0.0
        off = self.offs[lid % 4096] * self.period
        n = int(math.floor((total - off) / self.period)) + 1 if total >= off else 0
        if n <= 0 or n > 500000:
            return np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
        sk = (off + np.arange(n) * self.period).astype(np.float32)
        ok = self._unbroken(sk, lid)
        sk = sk[ok]
        c = np.stack([np.interp(sk, s, pts[:, 0]), np.interp(sk, s, pts[:, 1])], -1).astype(np.float32)
        d = np.interp(sk, s, tp).astype(np.float32) * 2.2
        return c, d


def _probe_line(t: int) -> np.ndarray:
    """A gently curved test line with one point per pixel (like the lines the effects draw)."""
    xs = np.arange(0, 200, 1.0)
    ys = t / 2 + 12 + xs * 0.02 + 0.4 * np.sin(xs / 9.0)
    return np.rint(np.stack([xs, ys], -1) * MUL).astype(np.int32)


def _measure(m: np.ndarray) -> float:
    return float(m[:, 20:180].sum(axis=0).mean()) / 255.0


@functools.lru_cache(maxsize=1)
def _thicknesses() -> np.ndarray:
    """OpenCV thicknesses that give distinct anti-aliased widths (it only draws about 1.4, 3.4, 5.4 ... px)."""
    th, last = [], -1.0
    for t in range(1, 42):
        m = np.zeros((t + 28, 200), np.uint8)
        cv2.polylines(m, [_probe_line(t)], False, 255, thickness=t, lineType=cv2.LINE_AA, shift=SHIFT)
        e = _measure(m)
        if e > last + 0.05:
            th.append(t)
            last = e
    return np.array(th, np.int32)


@functools.lru_cache(maxsize=1)
def _width_table() -> tuple[np.ndarray, np.ndarray]:
    """Measured line width for every width key (see ``_draws``), increasing."""
    th = _thicknesses()
    keys = np.arange(-7, 8 * (len(th) - 1))
    widths = []
    for key in keys:
        t_max = max([t for _s, t in _draws(int(key))] or [1])
        m = np.zeros((t_max + 28, 200), np.uint8)
        _paint(m, [(st, t, _probe_line(t_max)) for st, t in _draws(int(key))], [])
        widths.append(_measure(m))
    return keys.astype(np.int32), np.maximum.accumulate(np.array(widths, np.float32))


@functools.lru_cache(maxsize=1)
def _dot_table() -> np.ndarray:
    """Measured areas of anti-aliased filled circles for radii 0, 1/8, 2/8 ... px."""
    areas = []
    offsets = ((0, 0), (4, 0), (0, 4), (4, 4), (2, 2), (6, 2), (2, 6), (6, 6))   # averaged over sub-pixel positions
    for r8 in range(0, 8 * 64):
        n = r8 // 8 + 6
        tot = 0.0
        for ox, oy in offsets:
            m = np.zeros((2 * n + 2, 2 * n + 2), np.uint8)
            cv2.circle(m, (n * 8 + ox, n * 8 + oy), r8, 255, -1, lineType=cv2.LINE_AA, shift=SHIFT)
            tot += float(m.sum()) / 255.0
        areas.append(tot / len(offsets))
    return np.maximum.accumulate(np.array(areas, np.float32))


def _width_keys(tp: np.ndarray) -> np.ndarray:
    """Per-point width key whose measured width is closest to the wanted width ``tp`` (px)."""
    keys, widths = _width_table()
    W = np.asarray(tp, np.float32)
    i = np.clip(np.searchsorted(widths, W), 1, len(widths) - 1)
    lower = (W - widths[i - 1]) < (widths[i] - W)
    k = keys[np.where(lower, i - 1, i)]
    # beyond the table every thickness step adds the same width
    th = _thicknesses()
    dt = float(th[-1] - th[-2])
    c = float(widths[keys == 8 * (len(th) - 2)][0]) - float(th[-2])      # AA fringe added to the thickness
    u = (W - c - th[-1]) / dt
    big = 8 * (len(th) - 1) + np.floor(u) * 8 + np.rint((u - np.floor(u)) * 8)
    k = np.where(W > widths[-1], big, k)
    return np.where(W < widths[0] * 0.5, -8, k).astype(np.int32)


def _thick(j: int) -> int:
    th = _thicknesses()
    return int(th[j]) if j < len(th) else int(th[-1] + (th[-1] - th[-2]) * (j - len(th) + 1))


@functools.lru_cache(maxsize=1)
def _cap_table() -> np.ndarray:
    """How far past its end point each width key draws (OpenCV's round caps), in px."""
    keys, _widths = _width_table()
    caps = []
    for key in keys:
        draws = _draws(int(key))
        t = max(tt for _s, tt in draws)
        cov = []
        for L in (10, 40):
            m = np.zeros((t + 28, 2 * t + 100), np.uint8)
            xs = np.arange(t + 20, t + 20 + L + 0.5, 1.0)
            pts = np.rint(np.stack([xs, np.full_like(xs, t / 2 + 12.3)], -1) * MUL).astype(np.int32)
            _paint(m, [(st, tt, pts) for st, tt in draws], [])
            cov.append(float(m.sum()) / 255.0)
        w = max(1e-3, (cov[1] - cov[0]) / 30.0)
        caps.append(max(0.0, (cov[0] / w - 10.0) / 2.0))
    return np.array(caps, np.float32)


def _caps(tp: np.ndarray) -> np.ndarray:
    _keys, widths = _width_table()
    caps = _cap_table()
    c = caps[np.clip(np.searchsorted(widths, tp), 0, len(caps) - 1)]
    return np.where(tp > widths[-1], caps[-1] + (tp - widths[-1]) / 2.0, c)


def _runs_into(out: list, P: np.ndarray, q: np.ndarray) -> None:
    """Append runs of ``P`` with one width key (``q``: key per point)."""
    if len(P) < 2:
        return
    if q.min() == q.max():
        if q[0] > -8:
            out.append((int(q[0]), P))
        return
    lab = np.maximum(q[:-1], q[1:])
    cuts = np.flatnonzero(lab[1:] != lab[:-1]) + 1
    for a, e in zip(np.concatenate([[0], cuts]), np.concatenate([cuts, [len(lab)]])):
        if lab[a] > -8:
            out.append((int(lab[a]), P[a:e + 1]))


def _pieces(pts: np.ndarray, tp: np.ndarray, s: np.ndarray, intervals) -> list:
    """Drawable runs ``[(width key, points)]`` of a polyline: whole, or cut exactly to ``intervals``.

    Cut ends are pulled in by the size of OpenCV's round caps, so a dash is
    as long in the preview as in the export.
    """
    out: list = []
    if intervals is None:
        _runs_into(out, pts, _width_keys(tp))
        return out
    if not intervals:
        return out
    iv = np.array([(a, b, ca, cb) for a, b, ca, cb in intervals], np.float64)
    A, B = iv[:, 0].copy(), iv[:, 1].copy()
    mid = 0.5 * (A + B)
    A += np.where(iv[:, 2] > 0, _caps(np.interp(A, s, tp)), 0.0)
    B -= np.where(iv[:, 3] > 0, _caps(np.interp(B, s, tp)), 0.0)
    short = B <= A
    A[short] = B[short] = mid[short]
    ea = np.stack([np.interp(A, s, pts[:, 0]), np.interp(A, s, pts[:, 1])], -1).astype(np.float32)
    eb = np.stack([np.interp(B, s, pts[:, 0]), np.interp(B, s, pts[:, 1])], -1).astype(np.float32)
    ka, kb, kp = _width_keys(np.interp(A, s, tp)), _width_keys(np.interp(B, s, tp)), _width_keys(tp)
    i0s, i1s = np.searchsorted(s, A, "right"), np.searchsorted(s, B, "left")
    for j in range(len(A)):
        i0, i1 = int(i0s[j]), int(i1s[j])
        n = max(0, i1 - i0)
        P = np.empty((n + 2, 2), np.float32)
        P[0], P[-1] = ea[j], eb[j]
        if n:
            P[1:-1] = pts[i0:i1]
        q = np.empty(n + 2, np.int32)
        q[0], q[-1] = ka[j], kb[j]
        if n:
            q[1:-1] = kp[i0:i1]
        _runs_into(out, P, q)
    return out


def _draws(key: int):
    """(strength in eighths, OpenCV thickness) pairs that together draw the width ``key``.

    Key 8j + f: thickness number j at full strength over thickness j + 1 at
    strength f/8; negative keys draw the thinnest line fainter.
    """
    j, f = divmod(key, 8)
    if j < 0:
        return [(f, _thick(0))] if f else []
    out = [(8, _thick(j))]
    if f:
        out.append((f, _thick(j + 1)))
    return out


def _dot(d: float) -> list[tuple[int, int]]:
    """Draws ``[(strength in eighths, radius in 1/8 px)]`` that make a dot of diameter ``d``."""
    areas = _dot_table()
    a = math.pi * d * d / 4.0
    if a < areas[1]:
        st = int(round(8 * a / areas[1]))
        return [(st, 1)] if st else []
    i = int(min(len(areas) - 2, np.searchsorted(areas, a, side="right") - 1))
    f = int(round(8 * (a - areas[i]) / max(1e-6, areas[i + 1] - areas[i])))
    out = [(8, i)]
    if f >= 8:
        out = [(8, i + 1)]
    elif f > 0:
        out.append((f, i + 1))
    return out


def _paint(m: np.ndarray, lines, dots) -> None:
    """Draw ``lines`` [(strength, thickness, points)] and ``dots`` [(strength, x, y, r)] into ``m``.

    Fainter strokes go first, so anti-aliased overlaps keep the stronger value.
    """
    for st in range(1, 9):
        val = int(round(255 * st / 8))
        by_t: dict[int, list] = {}
        for s_, t, arr in lines:
            if s_ == st:
                by_t.setdefault(t, []).append(arr)
        for t, arrs in by_t.items():
            cv2.polylines(m, arrs, False, val, thickness=t, lineType=cv2.LINE_AA, shift=SHIFT)
        for s_, x, y, r in dots:
            if s_ == st:
                cv2.circle(m, (x, y), r, val, -1, lineType=cv2.LINE_AA, shift=SHIFT)


class _Canvas:
    """Line coverage for the traced effects, with exact (calibrated) line widths."""

    def __init__(self, h: int, w: int):
        self.h, self.w = h, w
        self.lines: list[tuple[int, int, np.ndarray]] = []
        self.dots: list[tuple[int, int, int, int]] = []

    def add_line(self, pts: np.ndarray, tp: np.ndarray, s: np.ndarray, intervals) -> None:
        for key, P in _pieces(pts, tp, s, intervals):
            ip = np.rint(P * MUL).astype(np.int32)
            for st, t in _draws(key):
                self.lines.append((st, t, ip))

    def add_dots(self, c: np.ndarray, d: np.ndarray) -> None:
        for (x, y), dd in zip(c, d):
            for st, r in _dot(float(dd)):
                self.dots.append((st, int(round(x * MUL)), int(round(y * MUL)), r))

    def coverage(self) -> np.ndarray:
        m = np.zeros((self.h, self.w), np.uint8)
        _paint(m, self.lines, self.dots)
        return m.astype(np.float32) * np.float32(1.0 / 255.0)


def _draw_traced(canvas: _Canvas, style: _Style, lines, lum_a: np.ndarray, sx: float, sy: float,
                 taper: float = 0.0) -> None:
    """Draw traced lines (analysis-grid points) at the render resolution.

    ``lines`` holds ``(points, closed, line_id, thickness_multiplier)``; the
    multiplier is a number or one value per point.
    """
    for pts, closed, lid, mult in lines:
        if style.dropped(lid):
            continue
        mult = np.broadcast_to(np.float32(mult), (len(pts),)).astype(np.float32)
        if closed:
            pts = np.vstack([pts, pts[:1]])
            mult = np.concatenate([mult, mult[:1]])
        lum = _bilinear(lum_a, pts[:, 0], pts[:, 1])
        rp = np.empty_like(pts, dtype=np.float32)
        rp[:, 0] = (pts[:, 0] + 0.5) * sx - 0.5
        rp[:, 1] = (pts[:, 1] + 0.5) * sy - 0.5
        rp, lum, mult = _resample(rp, style.step if style.fine else 1.0, lum, mult)
        s = _arclen(rp)
        tp = style.thickness(lum) * mult
        if taper > 0 and len(s) > 1:
            ramp = np.minimum(s, s[-1] - s) / max(1e-3, taper * style.h)
            tp = tp * (0.25 + 0.75 * np.clip(ramp, 0, 1))
        tp = _smooth1d(tp, 1.5)
        if style.stroke == "dotted":
            canvas.add_dots(*style.dots(rp, tp, s, lid))
        else:
            canvas.add_line(rp, tp, s, style.intervals(s, lid))


# ------------------------------------------------------------------ colours and compositing
def _light(p: dict) -> bool:
    if p["background"] == "colour":
        c = _hex(p["bg_colour"])
        return float(c @ np.float32([0.299, 0.587, 0.114])) > 140.0
    return p["background"] == "photo" and p["bg_dim"] < 0.45


def _line_colours(src: np.ndarray, hgt: np.ndarray, lum: np.ndarray, p: dict, light: bool = False) -> np.ndarray:
    """Line colours (any leading shape, last axis RGB) from the photo, the height or a fixed colour."""
    mode = p["colour"]
    if mode == "white":
        col = np.broadcast_to(np.float32([236, 242, 250]), src.shape)
    elif mode == "custom":
        col = np.broadcast_to(_hex(p["line_colour"]), src.shape)
    elif mode == "height":
        col = _gradient(hgt * 0.85 + lum * 0.15, GRADIENTS[p["gradient"]][1])
    elif light:  # ink on a light ground: the photo's hues at an ink-dark value (tone comes from the width)
        v = src.max(axis=-1, keepdims=True)
        wgt = np.clip(v / 90.0, 0, 1)
        col = (src / np.maximum(v, 1.0) * wgt + (1 - wgt)) * 100.0
    else:  # photo colours, lifted so the lines read on black
        col = src * 0.75 + 255.0 * 0.25 * hgt[..., None]
    return np.clip(col * p["brightness"], 0, 255).astype(np.float32)


def _tone_alpha(lum: np.ndarray, p: dict, light: bool) -> np.ndarray:
    f = p["fade"]
    t = (1.0 - lum) if light else lum
    return ((1 - f) + f * np.clip(t * 1.8, 0, 1)).astype(np.float32)


def _shift_x(a: np.ndarray, d: float) -> np.ndarray:
    h, w = a.shape[:2]
    m = np.float32([[1, 0, d], [0, 1, 0]])
    return cv2.warpAffine(np.ascontiguousarray(a), m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _compose(img: np.ndarray, P: np.ndarray, A: np.ndarray, p: dict, ctx, glow_sigma: float,
             extra_bg: np.ndarray | None = None, extra_mix: float = 0.0) -> np.ndarray:
    """Lines (premultiplied colour P, coverage A) over the chosen background, with RGB split and glow."""
    h, w = A.shape
    src = img[..., :3].astype(np.float32)
    bg_mode = p["background"]
    if bg_mode == "transparent" and not ctx.affect_alpha:
        ctx.warn("A transparent background needs 'Affect alpha'; black is used instead.")
        bg_mode = "black"
    if bg_mode == "photo":
        bg = src * (1.0 - p["bg_dim"])
    elif bg_mode == "colour":
        bg = np.broadcast_to(_hex(p["bg_colour"]), src.shape).astype(np.float32)
    else:
        bg = np.zeros_like(src)
    if extra_bg is not None and extra_mix > 0:
        bg = bg * (1.0 - extra_mix) + extra_bg * extra_mix
    d = p["rgb_split"] * h
    if d > 0.05:
        Pr = _shift_x(P[..., 0], d)
        Pc = _shift_x(P[..., 1:], -d)
        P = np.dstack([Pr, Pc])
        Ar, Ac = _shift_x(A, d), _shift_x(A, -d)
        A3 = np.dstack([Ar, Ac, Ac])
    else:
        A3 = A[..., None]
    out = bg * (1.0 - A3) + P
    if p["glow"] > 0:
        glow = _blur(P, max(1.0, glow_sigma)) * (p["glow"] * 1.5)
        out = 255.0 - (255.0 - out) * (1.0 - np.clip(glow / 255.0, 0, 1))
    res = img.copy()
    if bg_mode == "transparent":  # ``out`` is premultiplied: lines (and their glow) over nothing
        cov = A3.max(axis=-1)
        if extra_bg is not None and extra_mix > 0:
            cov = 1.0 - (1.0 - cov) * (1.0 - extra_mix)
        alpha = np.clip(np.maximum(cov, out.max(axis=-1) / 255.0), 0.0, 1.0)
        out = out / np.maximum(alpha, 1e-4)[..., None]
        res[..., 3] = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    res[..., :3] = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return res


def _finish_traced(img, canvas: _Canvas, p: dict, ctx, hgt_small: np.ndarray, glow_sigma: float,
                   extra_bg=None, extra_mix: float = 0.0) -> np.ndarray:
    """Colour the traced coverage from a per-pixel colour field and compose it."""
    h, w = img.shape[:2]
    A = canvas.coverage()
    lum = luminance(img).astype(np.float32)
    hgt = cv2.resize(hgt_small, (w, h), interpolation=cv2.INTER_LINEAR)
    light = _light(p)
    C = _line_colours(img[..., :3].astype(np.float32), hgt, lum, p, light)
    A = A * _tone_alpha(lum, p, light)
    return _compose(img, C * A[..., None], A, p, ctx, glow_sigma, extra_bg, extra_mix)


# ------------------------------------------------------------------ iso-lines
def _lid(level: int, pts: np.ndarray, ws: int, hs: int) -> int:
    """A line id that survives small changes (level + coarse position of the line)."""
    c = pts.mean(axis=0)
    qx = int(np.clip(c[0] / ws * 8, 0, 7))
    qy = int(np.clip(c[1] / hs * 8, 0, 7))
    return (int(level) * 92821 + qx * 7919 + qy * 104729) & 0x7FFFFFFF


def iso_lines(F: np.ndarray, min_len: float = 4.0, every: int = 1, max_lines: int = 40000):
    """Polylines where ``F`` crosses whole numbers (multiples of ``every``), in F's pixel coordinates.

    Returns ``[(points (n, 2), closed, level)]``.  All lines come from one
    contour trace of the even/odd bands of ``F`` and are then snapped onto the
    exact crossing, so they are smooth and sub-pixel accurate.
    """
    h, w = F.shape
    pad = 2
    Fp = cv2.copyMakeBorder(F.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    H2, W2 = Fp.shape
    stripes = (np.floor(Fp).astype(np.int64) & 1).astype(np.uint8)
    contours, _ = cv2.findContours(stripes, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if len(c) >= 3]
    if not contours:
        return []
    lens = np.array([len(c) for c in contours])
    allp = np.concatenate([c[:, 0, :] for c in contours]).astype(np.float32)
    x, y = allp[:, 0].copy(), allp[:, 1].copy()
    frame = (x <= 0) | (x >= W2 - 1) | (y <= 0) | (y >= H2 - 1)
    lev = np.rint(_bilinear(Fp, x, y))
    gy, gx = np.gradient(Fp)
    for _ in range(3):  # snap onto F == level (Newton steps along the gradient)
        f = _bilinear(Fp, x, y)
        ux, uy = _bilinear(gx, x, y), _bilinear(gy, x, y)
        k = (lev - f) / (ux * ux + uy * uy + 1e-6)
        x += np.clip(k * ux, -0.75, 0.75)
        y += np.clip(k * uy, -0.75, 0.75)
    resid = np.abs(_bilinear(Fp, x, y) - lev)
    bad = frame | (resid > 0.3) | ((lev.astype(np.int64) % every) != 0)
    out = []
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    for s0, n in zip(starts, lens):
        sl = slice(s0, s0 + n)
        bd, lv = bad[sl], lev[sl]
        cut = bd | (lv != np.roll(lv, 1))
        px = np.stack([x[sl], y[sl]], -1) - pad
        if not cut.any():
            if n >= 3 and float(_arclen(np.vstack([px, px[:1]]))[-1]) >= min_len:
                out.append((px, True, int(lv[0])))
            continue
        r = int(np.flatnonzero(cut)[0])
        order = np.roll(np.arange(n), -r)
        rid = np.cumsum(cut[order])
        good = ~bd[order]
        sel, rid = order[good], rid[good]
        if len(sel) < 3:
            continue
        for seg in np.split(sel, np.flatnonzero(np.diff(rid)) + 1):
            if len(seg) < 3:
                continue
            q = px[seg]
            if float(_arclen(q)[-1]) >= min_len:
                out.append((q, False, int(lv[seg[0]])))
        if len(out) > max_lines:
            break
    return out


def _grid(hs: int, ws: int):
    """Pixel-centre coordinates in units of the image height."""
    yy, xx = np.mgrid[0:hs, 0:ws].astype(np.float32)
    return (xx + 0.5) / hs, (yy + 0.5) / hs


# ------------------------------------------------------------------ Scanline Relief
@register
class ScanlineRelief(Effect):
    id = "scan_relief"
    name = "Scanline Relief"
    category = CAT
    supports_alpha = True
    supports_channels = False
    description = ("Rebuilds the image from stacked lines on black, each line lifted by the brightness (or AI depth) "
                   "underneath it -- the 3D scan-line look of analogue video synthesizers. Faces and shapes rise "
                   "out of the lines like a relief; front lines can hide the lines behind them.")
    preview_note = "Line spacing, height and thickness are fractions of the image height, so preview and export match."
    params = (
        cparam("source", "Height from", "luma", SOURCES, group="Lines"),
        cparam("direction", "Lines", "horizontal", (("horizontal", "Horizontal"), ("vertical", "Vertical"),
                                                    ("grid", "Wireframe grid")), group="Lines"),
        fparam("spacing", "Line spacing", 0.012, 0.003, 0.08, decimals=4, group="Lines",
               tooltip="Distance between lines, as a fraction of the image height."),
        fparam("height", "Relief height", 0.06, 0.0, 0.4, decimals=3, group="Lines",
               tooltip="How far bright areas lift their line (fraction of the image height)."),
        fparam("smooth", "Smoothing", 0.004, 0.0, 0.05, decimals=4, group="Lines"),
        fparam("detail", "Jagged detail", 0.45, 0.0, 2.0, group="Lines",
               tooltip="Spikes that fur, hair and eyes put into the lines."),
        fparam("grain", "Spike size", 0.002, 0.0005, 0.01, decimals=4, group="Lines",
               tooltip="Width of the jagged spikes (fraction of the image height). Small values give fine, hairy "
                       "lines; large values coarse, blocky ridges."),
        fparam("threshold", "Flat below", 0.08, 0.0, 0.9, group="Lines",
               tooltip="Areas darker than this stay flat."),
        bparam("occlusion", "Hide lines behind", True, group="Lines",
               tooltip="Front lines hide the lines behind them, like a 3D ridge plot."),
        *_stroke_params(thickness=0.0022),
        fparam("tear", "Line tearing", 0.0, 0.0, 1.0, group="Glitch"),
        fparam("jitter", "Signal jitter", 0.0, 0.0, 1.0, group="Glitch"),
        *_glitch_params(),
        *_colour_params(),
    )

    def process(self, img, p, ctx):
        h, w = img.shape[:2]
        R = _Relief.build(img, p, ctx)
        src = img[..., :3].astype(np.float32)
        lum = luminance(img).astype(np.float32)
        P = np.zeros_like(src)                 # premultiplied line colour
        A = np.zeros((h, w), np.float32)       # line coverage
        rng = ctx.sub_rng(1)
        style = _Style(p, ctx.sub_rng(2), h)
        d = p["direction"]
        if d in ("horizontal", "grid"):
            _draw_family(P, A, R, src, lum, p, rng, style, h, w, occlusion=p["occlusion"] and d == "horizontal",
                         cols=False)
        if d == "vertical":  # lines run top-to-bottom and are pushed sideways
            Pt, At = np.ascontiguousarray(P.transpose(1, 0, 2)), np.ascontiguousarray(A.T)
            _draw_family(Pt, At, R.T(), np.ascontiguousarray(src.transpose(1, 0, 2)),
                         np.ascontiguousarray(lum.T), p, rng, style, w, h, occlusion=p["occlusion"], cols=False,
                         unit=h)
            P, A = np.ascontiguousarray(Pt.transpose(1, 0, 2)), np.ascontiguousarray(At.T)
        if d == "grid":
            _draw_family(P, A, R, src, lum, p, rng, style, h, w, occlusion=False, cols=True)
        return _compose(img, P, A, p, ctx, p["spacing"] * h * 0.6)


def _draw_family(P, A, R: _Relief, src, lum, p, rng, style, h, w, *, occlusion: bool, cols: bool,
                 unit=None) -> None:
    """Draw one family of displaced lines into P/A (in place).  ``unit`` is the image height in pixels."""
    unit = float(unit or h)
    spacing = max(2.0, p["spacing"] * unit)
    amp = p["height"] * unit
    n = int(math.floor((w if cols else h) / spacing))
    fade = p["fade"]
    light = _light(p)
    RT = R.T() if cols else R
    # seeded glitches (resolution independent: one draw per line, noise along a fixed lattice)
    tears = rng.normal(0, 1, n) * (rng.random(n) < 0.25 + 0.5 * p["tear"]) * p["tear"] * 0.05
    jit_lat = rng.normal(0, 1, (n, 97)).astype(np.float32)
    for i in range(n):
        c0 = (i + 0.5) * spacing
        lid = i + (50000 if cols else 0)
        if cols:  # wireframe columns: x fixed, points move up by the height
            x0 = int(min(w - 1, c0))
            Y, u, hv = RT.row(x0)
            k = np.clip(np.rint(u).astype(np.int64), 0, h - 1)
            src_l, lum_l = src[k, x0], lum[k, x0]
            pts = np.stack([np.full(len(Y), c0, np.float32), Y - hv * amp], -1)
            pos, base_y = Y, None
        else:
            y0 = int(min(h - 1, c0))
            X, u, hv = R.row(y0, float(tears[i] * w) if p["tear"] > 0 else 0.0)
            k = np.clip(np.rint(u).astype(np.int64), 0, w - 1)
            src_l, lum_l = src[y0, k], lum[y0, k]
            yy = c0 - hv * amp
            if p["jitter"] > 0:
                j = cv2.resize(jit_lat[i:i + 1], (w, 1), interpolation=cv2.INTER_CUBIC)[0]
                yy = yy + np.interp(X, np.arange(w, dtype=np.float32), j) * (p["jitter"] * spacing * 0.35)
            pts = np.stack([X, yy], -1).astype(np.float32)
            pos, base_y = X, (c0 if occlusion else None)
        dropped = style.dropped(lid)
        if dropped and base_y is None:
            continue
        colour = _line_colours(src_l, hv, lum_l, p, light)
        alpha = (1 - fade) + fade * np.clip(hv * 1.5 + (1 - lum_l if light else lum_l) * 0.6, 0, 1)
        tp = _smooth1d(style.thickness(lum_l), 2.0)
        s = _arclen(pts)
        if dropped:
            pieces, dots = [], None
        elif style.stroke == "dotted":
            pieces, dots = [], style.dots(pts, tp, s, lid)
        else:
            pieces, dots = _pieces(pts, tp, s, style.intervals(s, lid)), None
        _stroke(P, A, pts, pos, cols, colour, alpha.astype(np.float32), tp, pieces, dots, base_y, w, h)


def _stroke(P, A, pts, pos, cols, colour, alpha, tp, pieces, dots, base_y, w, h) -> None:
    """Draw an anti-aliased line with per-point colour, width and gaps; optionally hide what lies under it.

    ``pos`` is each point's position along the line's own axis (x for rows, the source row for columns).  The work
    is done in the line's own window: a strip of rows, or for columns a narrow band of columns."""
    t_max = float(max(tp.max() * 2.2, 1.0)) if len(tp) else 1.0
    y_lo = int(max(0, math.floor(np.nanmin(pts[:, 1]) - t_max) - 2))
    y_hi = int(min(h, math.ceil(max(np.nanmax(pts[:, 1]), base_y or 0) + t_max) + 3))
    x_lo, x_hi = 0, w
    if cols:
        x_lo = int(max(0, math.floor(np.nanmin(pts[:, 0]) - t_max) - 2))
        x_hi = int(min(w, math.ceil(np.nanmax(pts[:, 0]) + t_max) + 3))
    if y_hi <= y_lo or x_hi <= x_lo:
        return
    sh, sw = y_hi - y_lo, x_hi - x_lo
    off = np.float32([x_lo, y_lo])
    if base_y is not None:  # hidden lines: the area between this line and its baseline covers older lines
        ip = np.rint((pts - off) * MUL).astype(np.int32)
        fill = np.zeros((sh, sw), np.uint8)
        poly = np.concatenate([ip, np.int32([[int((w - 1 - x_lo) * MUL), int((base_y - y_lo) * MUL)],
                                             [int(-x_lo * MUL), int((base_y - y_lo) * MUL)]])])
        cv2.fillPoly(fill, [poly.reshape(-1, 1, 2)], 255, lineType=cv2.LINE_AA, shift=SHIFT)
        f = fill.astype(np.float32) / 255.0
        P[y_lo:y_hi, x_lo:x_hi] *= (1.0 - f)[..., None]
        A[y_lo:y_hi, x_lo:x_hi] *= (1.0 - f)
    m = np.zeros((sh, sw), np.uint8)
    lines = [(st, t, np.rint((Q - off) * MUL).astype(np.int32)) for key, Q in pieces for st, t in _draws(key)]
    dl = []
    if dots is not None:
        for (x, y), dd in zip(*dots):
            for st, r in _dot(float(dd)):
                dl.append((st, int(round((x - x_lo) * MUL)), int(round((y - y_lo) * MUL)), r))
    _paint(m, lines, dl)
    cov = m.astype(np.float32) / 255.0
    if not cov.any():
        return
    # colour/alpha of the point at each pixel column (rows) or pixel row (columns)
    if not cols:
        idx = np.clip(np.searchsorted(pos, np.arange(x_lo, x_hi)), 0, len(pts) - 1)
        col_map = np.broadcast_to(colour[idx][None], (sh, sw, 3))
        a_map = np.broadcast_to(alpha[idx][None], (sh, sw))
    else:
        ys = np.clip(np.searchsorted(pos, np.arange(y_lo, y_hi)), 0, len(pts) - 1)
        col_map = np.broadcast_to(colour[ys][:, None], (sh, sw, 3))
        a_map = np.broadcast_to(alpha[ys][:, None], (sh, sw))
    k = cov * a_map
    win = (slice(y_lo, y_hi), slice(x_lo, x_hi))
    P[win] = P[win] * (1.0 - k[..., None]) + col_map * k[..., None]
    A[win] = A[win] * (1.0 - k) + k


# ------------------------------------------------------------------ Topographic Contours
@register
class TopoContours(Effect):
    id = "topo_contours"
    name = "Topographic Contours"
    category = CAT
    supports_alpha = True
    supports_channels = False
    description = ("Redraws the picture as contour lines, like a topographic map: every line follows one level of "
                   "brightness (or AI depth), wrapping around faces and shapes. Every Nth line is an index line.")
    preview_note = "Contours are traced on a fixed grid, so preview and export show the same lines."
    params = (
        cparam("source", "Height from", "luma", SOURCES, group="Lines"),
        iparam("levels", "Contour levels", 18, 2, 80, group="Lines", tooltip="Number of lines from dark to bright."),
        fparam("offset", "Level offset", 0.0, 0.0, 1.0, group="Lines",
               tooltip="Slides every contour up or down the slope."),
        fparam("smooth", "Smoothing", 0.008, 0.0, 0.05, decimals=4, group="Lines"),
        fparam("detail", "Jagged detail", 0.0, 0.0, 2.0, group="Lines"),
        iparam("index_every", "Index line every", 5, 0, 20, group="Lines",
               tooltip="Every Nth contour is drawn heavier, as on a map (0 = off)."),
        fparam("min_length", "Skip specks under", 0.02, 0.0, 0.2, decimals=3, group="Lines",
               tooltip="Contours shorter than this (fraction of the image height) are left out."),
        *_stroke_params(thickness=0.0014),
        *_glitch_params(),
        *_colour_params(),
        fparam("terraces", "Terrace fill", 0.0, 0.0, 1.0, group="Colour",
               tooltip="Fills the bands between contours with the gradient colours, like a relief map."),
    )

    def process(self, img, p, ctx):
        h, w = img.shape[:2]
        small = _resize_long(img, ANALYSIS)
        hs, ws = small.shape[:2]
        H = height_field(small, p, ctx)
        F = H * p["levels"] + p["offset"]
        traced = iso_lines(F, min_len=p["min_length"] * hs)
        every = p["index_every"]
        lines = [(q, closed, _lid(lv, q, ws, hs), 2.0 if every and lv % every == 0 else 1.0)
                 for q, closed, lv in traced]
        style = _Style(p, ctx.sub_rng(2), h)
        canvas = _Canvas(h, w)
        _draw_traced(canvas, style, lines, luminance(small).astype(np.float32), w / ws, h / hs)
        extra = None
        if p["terraces"] > 0:
            band = np.floor(F) / max(1, p["levels"])
            band = cv2.resize(band.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
            extra = _gradient(band, GRADIENTS[p["gradient"]][1])
        return _finish_traced(img, canvas, p, ctx, H, 0.005 * h, extra, p["terraces"])


# ------------------------------------------------------------------ Engraving
@register
class Engraving(Effect):
    id = "engraving"
    name = "Engraving"
    category = CAT
    supports_alpha = True
    supports_channels = False
    description = ("Banknote-style engraving: fine parallel lines that swell in the shadows and bend with the "
                   "forms, with optional cross-hatching in the darkest areas.")
    preview_note = "Lines are traced on a fixed grid, so preview and export show the same engraving."
    params = (
        cparam("pattern", "Pattern", "lines", (("lines", "Straight lines"), ("waves", "Wavy lines"),
                                               ("circles", "Concentric circles")), group="Lines"),
        fparam("spacing", "Line spacing", 0.006, 0.003, 0.05, decimals=4, group="Lines",
               tooltip="Distance between lines, as a fraction of the image height."),
        fparam("angle", "Line angle", 12.0, -90.0, 90.0, decimals=1, group="Lines"),
        cparam("source", "Bend from", "luma", SOURCES, group="Lines"),
        fparam("bend", "Bend with forms", 0.012, -0.08, 0.08, decimals=4, group="Lines",
               tooltip="How far the lines are pushed by the picture, like a relief (fraction of height)."),
        fparam("smooth", "Smoothing", 0.01, 0.0, 0.05, decimals=4, group="Lines"),
        fparam("wave", "Wave size", 0.006, 0.0, 0.05, decimals=4, group="Lines", show_if=("pattern", ("waves",))),
        fparam("wave_length", "Wave length", 0.08, 0.01, 0.5, decimals=3, group="Lines",
               show_if=("pattern", ("waves",))),
        fparam("cx", "Centre X", 0.5, 0.0, 1.0, group="Lines", show_if=("pattern", ("circles",))),
        fparam("cy", "Centre Y", 0.4, 0.0, 1.0, group="Lines", show_if=("pattern", ("circles",))),
        fparam("hatch", "Cross-hatch below", 0.25, 0.0, 1.0, group="Lines",
               tooltip="Areas darker than this get a second set of crossing lines (0 = off)."),
        fparam("hatch_angle", "Hatch angle", 60.0, 10.0, 170.0, decimals=1, group="Lines"),
        *_stroke_params(thickness=0.0016, thick_by=-1.0, hi=0.02),
        *_glitch_params(),
        *_colour_params(brightness=1.0, fade=0.0, glow=0.0, background="colour", bg_colour="#f1e9d2",
                        line_colour="#1f3d2b"),
    )

    def process(self, img, p, ctx):
        h, w = img.shape[:2]
        small = _resize_long(img, ANALYSIS)
        hs, ws = small.shape[:2]
        X, Y = _grid(hs, ws)
        H = height_field(small, p, ctx)
        lum_s = cv2.GaussianBlur(luminance(small).astype(np.float32), (0, 0), max(0.6, 0.0015 * hs))
        sp = p["spacing"]
        bend = p["bend"] * (H - 0.5)

        def field(angle_deg: float) -> np.ndarray:
            a = math.radians(angle_deg)          # direction of the lines (0 = horizontal)
            u = -X * math.sin(a) + Y * math.cos(a)
            v = X * math.cos(a) + Y * math.sin(a)
            if p["pattern"] == "circles":
                u = np.hypot(X - p["cx"] * ws / hs, Y - p["cy"])
            elif p["pattern"] == "waves":
                u = u + p["wave"] * np.sin(2 * np.pi * v / p["wave_length"])
            return (u + bend) / sp

        style = _Style(p, ctx.sub_rng(2), h)
        canvas = _Canvas(h, w)
        min_len = 0.01 * hs
        main = [(q, closed, _lid(lv, q, ws, hs), 1.0) for q, closed, lv in iso_lines(field(p["angle"]), min_len)]
        _draw_traced(canvas, style, main, lum_s, w / ws, h / hs)
        if p["hatch"] > 0:  # crossing lines that fade in as the tone gets darker than the threshold
            hatch = []
            for q, closed, lv in iso_lines(field(p["angle"] + p["hatch_angle"]), min_len):
                dark = _bilinear(lum_s, q[:, 0], q[:, 1])
                m = np.clip((p["hatch"] - dark) / max(0.05, p["hatch"] * 0.5), 0, 1)
                if m.max() <= 0:
                    continue
                hatch.append((q, closed, 7_000_000 + _lid(lv, q, ws, hs), m))
            for q, closed, lid, m in hatch:
                _draw_hatch(canvas, style, q, closed, lid, m, lum_s, w / ws, h / hs)
        return _finish_traced(img, canvas, p, ctx, H, sp * h * 0.6)


def _draw_hatch(canvas, style, q, closed, lid, m, lum_s, sx, sy) -> None:
    """Hatching lines: drawn only where the shadow factor ``m`` is above zero."""
    keep = m > 0.02
    for seg in np.split(np.arange(len(q)), np.flatnonzero(np.diff(keep.astype(np.int8))) + 1):
        if len(seg) >= 3 and keep[seg[0]]:
            _draw_traced(canvas, style, [(q[seg], False, lid, m[seg])], lum_s, sx, sy)


# ------------------------------------------------------------------ Radial Rings
@register
class RadialRings(Effect):
    id = "ripple_rings"
    name = "Radial Rings"
    category = CAT
    supports_alpha = True
    supports_channels = False
    description = ("Concentric ripple rings spreading from a centre and pushed outwards by the picture, so the "
                   "subject appears as a distortion in the rings. Several centres interfere; arms make spirals.")
    preview_note = "Rings are traced on a fixed grid, so preview and export show the same lines."
    params = (
        fparam("spacing", "Ring spacing", 0.012, 0.003, 0.08, decimals=4, group="Lines"),
        fparam("push", "Push by picture", 0.07, -0.3, 0.3, decimals=3, group="Lines",
               tooltip="How far bright areas push the rings outwards (negative: inwards)."),
        cparam("source", "Push from", "luma", SOURCES, group="Lines"),
        fparam("smooth", "Smoothing", 0.005, 0.0, 0.05, decimals=4, group="Lines"),
        fparam("detail", "Jagged detail", 0.2, 0.0, 2.0, group="Lines"),
        fparam("cx", "Centre X", 0.5, 0.0, 1.0, group="Lines"),
        fparam("cy", "Centre Y", 0.5, 0.0, 1.0, group="Lines"),
        Param("centres", "Extra centres", POINTS, [], group="Lines",
              tooltip="Pick on image: click to add ring centres; the rings of all centres meet and interfere."),
        fparam("wobble", "Wobble", 0.0, 0.0, 0.05, decimals=4, group="Lines",
               tooltip="Waviness around each ring (fraction of the image height)."),
        iparam("lobes", "Wobble lobes", 7, 1, 40, group="Lines"),
        iparam("arms", "Spiral arms", 0, 0, 12, group="Lines", tooltip="0 = closed rings, otherwise a spiral."),
        *_stroke_params(),
        *_glitch_params(),
        *_colour_params(),
    )

    def process(self, img, p, ctx):
        h, w = img.shape[:2]
        small = _resize_long(img, ANALYSIS)
        hs, ws = small.shape[:2]
        X, Y = _grid(hs, ws)
        H = height_field(small, p, ctx)
        aspect = ws / hs
        centres = [(p["cx"] * aspect, p["cy"])] + [(c[0] * aspect, c[1]) for c in p["centres"]]
        D = np.full(X.shape, np.inf, np.float32)
        ang = np.zeros_like(X)
        for cx, cy in centres:
            dx, dy = X - cx, Y - cy
            d = np.hypot(dx, dy)
            closer = d < D
            D = np.where(closer, d, D)
            ang = np.where(closer, np.arctan2(dy, dx), ang)
        r = D - p["push"] * H
        if p["wobble"] > 0:
            r = r + p["wobble"] * np.sin(p["lobes"] * ang + 0.7)
        F = r / p["spacing"]
        every = 1
        if p["arms"]:
            F = F + p["arms"] * ang / (2 * np.pi)
            if p["arms"] % 2:  # keep the even/odd bands consistent across the angle seam
                F, every = F * 2.0, 2
        traced = iso_lines(F, 0.01 * hs, every)
        lines = [(q, closed, _lid(lv // every, q, ws, hs), 1.0) for q, closed, lv in traced]
        style = _Style(p, ctx.sub_rng(2), h)
        canvas = _Canvas(h, w)
        _draw_traced(canvas, style, lines, luminance(small).astype(np.float32), w / ws, h / hs)
        return _finish_traced(img, canvas, p, ctx, H, p["spacing"] * h * 0.6)


# ------------------------------------------------------------------ Flow Lines
@register
class FlowLines(Effect):
    id = "flow_lines"
    name = "Flow Lines"
    category = CAT
    supports_alpha = True
    supports_channels = False
    description = ("Redraws the picture with evenly spaced streamlines that follow its edges and shapes (or cross "
                   "them, or swirl), like a pen drawing of a flow field.")
    preview_note = "Streamlines are traced on a fixed grid, so preview and export show the same lines."
    params = (
        cparam("follow", "Lines", "along", (("along", "Follow edges"), ("across", "Cross edges"),
                                            ("swirl", "Swirl")), group="Lines"),
        fparam("spacing", "Line spacing", 0.01, 0.004, 0.06, decimals=4, group="Lines",
               tooltip="Minimum distance between lines, as a fraction of the image height."),
        fparam("length", "Max line length", 0.35, 0.03, 2.0, decimals=3, group="Lines"),
        fparam("smooth", "Smoothing", 0.012, 0.0, 0.06, decimals=4, group="Lines",
               tooltip="Blurs the direction field: higher values give longer, calmer curves."),
        fparam("turbulence", "Turbulence", 0.15, 0.0, 1.0, group="Lines"),
        bparam("taper", "Taper ends", True, group="Lines"),
        *_stroke_params(thickness=0.0024),
        *_glitch_params(),
        *_colour_params(),
    )

    def process(self, img, p, ctx):
        h, w = img.shape[:2]
        small = _resize_long(img, ANALYSIS)
        hs, ws = small.shape[:2]
        lum_s = luminance(small).astype(np.float32)
        lines = flow_streamlines(lum_s, p, ctx.sub_rng(3), ctx)
        style = _Style(p, ctx.sub_rng(2), h)
        canvas = _Canvas(h, w)
        _draw_traced(canvas, style, lines, lum_s, w / ws, h / hs, taper=0.04 if p["taper"] else 0.0)
        return _finish_traced(img, canvas, p, ctx, lum_s, p["spacing"] * h * 0.5)


def _direction_field(lum: np.ndarray, p: dict, rng: np.random.Generator):
    """Doubled-angle direction field (c2, s2), an extra angle field and the base angle offset."""
    g = _resize_long(lum, FLOW_RES)
    gh, gw = g.shape
    L = float(max(gh, gw))
    lat = rng.normal(0, 1, (2, 7, 7)).astype(np.float32)
    lat2 = rng.normal(0, 1, (24, 24)).astype(np.float32)
    big = cv2.resize(lat[0], (gw, gh), interpolation=cv2.INTER_CUBIC) * np.pi
    turb = cv2.resize(lat2, (gw, gh), interpolation=cv2.INTER_CUBIC) * p["turbulence"] * 0.9
    g = cv2.GaussianBlur(g, (0, 0), max(0.8, 0.003 * L))
    sig = max(0.8, p["smooth"] * L)
    if p["follow"] == "swirl":
        psi = cv2.GaussianBlur(cv2.resize(lat[1], (gw, gh), interpolation=cv2.INTER_CUBIC) * 0.5 + g * 1.5,
                               (0, 0), sig)
        py, px = np.gradient(psi)
        a = np.arctan2(-px, py)
        return np.cos(2 * a).astype(np.float32), np.sin(2 * a).astype(np.float32), turb, 0.0
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    j11 = cv2.GaussianBlur(gx * gx, (0, 0), sig)
    j12 = cv2.GaussianBlur(gx * gy, (0, 0), sig)
    j22 = cv2.GaussianBlur(gy * gy, (0, 0), sig)
    c2, s2 = j11 - j22, 2 * j12
    ref = float(np.percentile(np.hypot(c2, s2), 90)) + 1e-9
    c2 = c2 / ref + 0.05 * np.cos(2 * big)        # flat areas fall back to a smooth seeded field
    s2 = s2 / ref + 0.05 * np.sin(2 * big)
    off = np.pi / 2 if p["follow"] == "along" else 0.0
    return c2.astype(np.float32), s2.astype(np.float32), turb, off


def _trace(field, seeds: np.ndarray, step: float, nsteps: int, sign: float, scale: float, ws: int, hs: int):
    """RK2 streamlines through an orientation field, all seeds at once.  Returns (nsteps+1, n, 2)."""
    stack, off = field

    def dirs(q):
        v = _bilinear(stack, (q[:, 0] + 0.5) * scale - 0.5, (q[:, 1] + 0.5) * scale - 0.5)
        a = 0.5 * np.arctan2(v[:, 1], v[:, 0]) + off + v[:, 2]
        return np.stack([np.cos(a), np.sin(a)], -1).astype(np.float32)

    n = len(seeds)
    pos = seeds.astype(np.float32).copy()
    traj = np.full((nsteps + 1, n, 2), np.nan, np.float32)
    traj[0] = pos
    alive = np.ones(n, bool)
    prev = None
    for k in range(nsteps):
        d = dirs(pos)
        d *= (sign if prev is None else np.where(np.sum(d * prev, 1) < 0, -1.0, 1.0)[:, None])
        d2 = dirs(pos + d * (step * 0.5))
        d2 *= np.where(np.sum(d2 * d, 1) < 0, -1.0, 1.0)[:, None]
        if prev is not None:
            alive &= np.sum(d2 * prev, 1) > 0.5          # stop at sharp turns (singular points)
        pos = pos + d2 * step
        alive &= (pos[:, 0] >= -0.5) & (pos[:, 0] <= ws - 0.5) & (pos[:, 1] >= -0.5) & (pos[:, 1] <= hs - 0.5)
        traj[k + 1] = np.where(alive[:, None], pos, np.nan)
        prev = d2
        if not alive.any():
            break
    return traj


def flow_streamlines(lum: np.ndarray, p: dict, rng: np.random.Generator, ctx=None):
    """Evenly spaced streamlines (in ``lum``'s pixel coordinates), seeded independently of the resolution."""
    hs, ws = lum.shape
    c2, s2, add, off = _direction_field(lum, p, rng)
    field = (np.dstack([c2, s2, add]).astype(np.float32), off)
    scale = c2.shape[0] / hs
    dsep = max(2.0, p["spacing"] * hs)
    step = dsep * 0.35
    nsteps = int(min(600, max(4, math.ceil(p["length"] * hs * 0.5 / step))))
    min_len = max(2.5 * dsep, 0.1 * p["length"] * hs)
    # jittered grid of candidate seeds, visited in a seeded random order
    nx, ny = max(1, int(ws / dsep)), max(1, int(hs / dsep))
    while nx * ny > 40000:
        nx, ny = max(1, nx * 3 // 4), max(1, ny * 3 // 4)
    gy, gx = np.mgrid[0:ny, 0:nx].astype(np.float32)
    jit = rng.random((ny, nx, 2)).astype(np.float32)
    seeds = np.stack([(gx + jit[..., 0]) * (ws / nx), (gy + jit[..., 1]) * (hs / ny)], -1).reshape(-1, 2)
    order = rng.permutation(len(seeds))
    cell = dsep / 3.0
    occ = np.zeros((int(hs / cell) + 2, int(ws / cell) + 2), np.uint8)   # lines stop near these
    sep = np.zeros_like(occ)                                              # seeds keep this distance

    def cells(q):
        return (np.clip(q[:, 1] / cell, 0, occ.shape[0] - 1).astype(np.int32),
                np.clip(q[:, 0] / cell, 0, occ.shape[1] - 1).astype(np.int32))

    def trim(seq):
        seq = seq[~np.isnan(seq[:, 0])]
        cy, cx = cells(seq)
        hit = occ[cy, cx] > 0
        hit[0] = False
        if hit.any():
            seq = seq[:int(np.argmax(hit))]
        d = np.hypot(*(seq - seq[0]).T)
        away = np.flatnonzero(d > 2 * dsep)
        if away.size:
            back = np.flatnonzero(d[away[0]:] < 0.5 * dsep)
            if back.size:
                return seq[:away[0] + back[0] + 1], True
        return seq, False

    lines = []
    pos = 0
    while pos < len(order):
        if ctx is not None:
            ctx.check()
        # gather the next batch of seeds that are still free (most are taken once the picture fills up)
        cand = []
        while pos < len(order) and len(cand) < 512:
            chunk = order[pos:pos + 2048]
            cy, cx = cells(seeds[chunk])
            free = np.flatnonzero(sep[cy, cx] == 0)[:512 - len(cand)]
            cand.extend(chunk[free].tolist())
            pos += int(free[-1]) + 1 if len(cand) >= 512 else len(chunk)
        if not cand:
            continue
        cand = np.array(cand)
        fwd = _trace(field, seeds[cand], step, nsteps, 1.0, scale, ws, hs)
        bwd = _trace(field, seeds[cand], step, nsteps, -1.0, scale, ws, hs)
        for j, i in enumerate(cand):
            sy, sx = cells(seeds[i:i + 1])
            if sep[sy[0], sx[0]]:
                continue
            f, looped = trim(fwd[:, j])
            if looped:
                line = f
            else:
                b, _ = trim(bwd[:, j])
                line = np.vstack([b[::-1], f[1:]])
            if len(line) < 3 or float(_arclen(line)[-1]) < min_len:
                continue
            c = np.rint(line / cell).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(occ, [c], False, 1, thickness=3)
            cv2.polylines(sep, [c], False, 1, thickness=6)
            lines.append((line.astype(np.float32), False, int(i), 1.0))
    return lines
