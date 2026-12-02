"""Line Art effects: images rebuilt from displaced lines.

Scanline Relief recreates the look of analogue scan-line video synthesizers
(the Rutt-Etra family): the picture is redrawn as stacked lines on black,
each line lifted by the brightness (or AI depth) underneath it, so shapes
rise out of the lines like a relief.  Front lines can hide the lines behind
them (hidden-line removal), as in a 3D ridge plot.

All sizes are fractions of the image height, so the reduced preview and the
full-resolution export draw the same number of lines in the same places.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..ops import luminance
from ..params import COLOR, Param, bparam, cparam, fparam
from .base import Effect, register

CAT = "Line Art"
GRADIENTS = {
    "ice": ("Ice", ["#1b2a4a", "#3d7cc9", "#9fd8ff", "#ffffff"]),
    "acid": ("Acid", ["#20003a", "#ff00c8", "#00f0ff", "#d4ff00"]),
    "heat": ("Heat", ["#140008", "#8a0f2a", "#ff6a00", "#fff4c2"]),
    "synth": ("Synthwave", ["#12002e", "#7b2cff", "#ff2fa8", "#ffd36e"]),
}


def _hex(c: str) -> np.ndarray:
    from ..params import color_to_rgb  # noqa: PLC0415

    return np.float32(color_to_rgb(c))


def _gradient(t: np.ndarray, stops: list[str]) -> np.ndarray:
    cols = np.array([_hex(s) for s in stops], np.float32)
    xp = np.linspace(0, 1, len(stops))
    t = np.clip(t, 0, 1)
    return np.stack([np.interp(t, xp, cols[:, c]) for c in range(3)], -1).astype(np.float32)


def height_field(img: np.ndarray, p: dict, ctx) -> np.ndarray:
    """0..1 relief height at render resolution."""
    h, w = img.shape[:2]
    L = float(max(h, w))
    lum = luminance(img).astype(np.float32)
    src = p["source"]
    if src == "depth":
        from ...ai import analysis  # noqa: PLC0415 - optional, cached inference

        d = analysis.robust_normalise(analysis.depth(ctx, img))
        base = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
    elif src == "edges":
        g = cv2.GaussianBlur(lum, (0, 0), max(0.6, 0.002 * L))
        gy, gx = np.gradient(g)
        m = np.sqrt(gx * gx + gy * gy)
        base = np.clip(m / (np.percentile(m, 99) + 1e-6), 0, 1)
    else:
        base = 1.0 - lum if src == "inverse" else lum
    sig = p["smooth"] * L
    smooth = cv2.GaussianBlur(base, (0, 0), sig) if sig >= 0.4 else base
    if p["detail"] > 0:  # jagged high-frequency detail (eyes, hair) on top of the smooth relief
        fine = base - cv2.GaussianBlur(base, (0, 0), max(0.6, 0.004 * L))
        smooth = smooth + fine * p["detail"] * 2.0
    thr = p["threshold"]
    return np.clip((smooth - thr) / max(1e-3, 1.0 - thr), 0, 1).astype(np.float32)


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
        cparam("source", "Height from", "luma", (("luma", "Brightness"), ("inverse", "Inverted brightness"),
                                                 ("edges", "Edges"), ("depth", "AI depth (Depth Anything, optional)")),
               group="Lines"),
        cparam("direction", "Lines", "horizontal", (("horizontal", "Horizontal"), ("vertical", "Vertical"),
                                                    ("grid", "Wireframe grid")), group="Lines"),
        fparam("spacing", "Line spacing", 0.012, 0.003, 0.08, decimals=4, group="Lines",
               tooltip="Distance between lines, as a fraction of the image height."),
        fparam("height", "Relief height", 0.06, 0.0, 0.4, decimals=3, group="Lines",
               tooltip="How far bright areas lift their line (fraction of the image height)."),
        fparam("thickness", "Line thickness", 0.0016, 0.0003, 0.012, decimals=4, group="Lines"),
        fparam("smooth", "Smoothing", 0.004, 0.0, 0.05, decimals=4, group="Lines"),
        fparam("detail", "Jagged detail", 0.45, 0.0, 2.0, group="Lines"),
        fparam("threshold", "Flat below", 0.08, 0.0, 0.9, group="Lines",
               tooltip="Areas darker than this stay flat."),
        bparam("occlusion", "Front lines hide the lines behind", True, group="Lines"),
        fparam("tear", "Line tearing", 0.0, 0.0, 1.0, group="Glitch"),
        fparam("jitter", "Signal jitter", 0.0, 0.0, 1.0, group="Glitch"),
        cparam("colour", "Line colour", "photo", (("photo", "Photo colours"), ("white", "White"),
                                                  ("height", "Height gradient"), ("custom", "Custom colour")),
               group="Colour"),
        Param("line_colour", "Custom colour", COLOR, "#e8f4ff", group="Colour", show_if=("colour", ("custom",))),
        cparam("gradient", "Gradient", "ice", tuple((k, v[0]) for k, v in GRADIENTS.items()), group="Colour",
               show_if=("colour", ("height",))),
        fparam("brightness", "Line brightness", 1.35, 0.2, 3.0, group="Colour"),
        fparam("fade", "Fade lines in dark areas", 0.6, 0.0, 1.0, group="Colour"),
        fparam("glow", "Glow", 0.25, 0.0, 1.5, group="Colour"),
        cparam("background", "Background", "black", (("black", "Black"), ("photo", "Dimmed photo"),
                                                     ("colour", "Colour"), ("transparent", "Transparent")),
               group="Colour"),
        Param("bg_colour", "Background colour", COLOR, "#05060a", group="Colour",
              show_if=("background", ("colour",))),
        fparam("bg_dim", "Photo dimming", 0.85, 0.0, 1.0, group="Colour", show_if=("background", ("photo",))),
    )

    def process(self, img, p, ctx):
        h, w = img.shape[:2]
        H = height_field(img, p, ctx)
        src = img[..., :3].astype(np.float32)
        lum = luminance(img).astype(np.float32)
        # background
        bg_mode = p["background"]
        if bg_mode == "transparent" and not ctx.affect_alpha:
            ctx.warn("A transparent background needs 'Affect alpha'; black is used instead.")
            bg_mode = "black"
        if bg_mode == "photo":
            bg = src * (1.0 - p["bg_dim"])
        elif bg_mode == "colour":
            bg = np.broadcast_to(_hex(p["bg_colour"]), src.shape).copy()
        else:
            bg = np.zeros_like(src)
        P = np.zeros_like(src)                 # premultiplied line colour
        A = np.zeros((h, w), np.float32)       # line coverage
        rng = ctx.sub_rng(1)
        d = p["direction"]
        if d in ("horizontal", "grid"):
            _draw_family(P, A, H, src, lum, p, rng, h, w, occlusion=p["occlusion"] and d == "horizontal",
                         cols=False)
        if d == "vertical":  # lines run top-to-bottom and are pushed sideways
            Pt, At = np.ascontiguousarray(P.transpose(1, 0, 2)), np.ascontiguousarray(A.T)
            _draw_family(Pt, At, np.ascontiguousarray(H.T), np.ascontiguousarray(src.transpose(1, 0, 2)),
                         np.ascontiguousarray(lum.T), p, rng, w, h, occlusion=p["occlusion"], cols=False)
            P, A = Pt.transpose(1, 0, 2), At.T
        if d == "grid":
            _draw_family(P, A, H, src, lum, p, rng, h, w, occlusion=False, cols=True)
        out = bg * (1.0 - A[..., None]) + P
        if p["glow"] > 0:
            sig = max(1.0, p["spacing"] * h * 0.6)
            glow = cv2.GaussianBlur(P, (0, 0), sig) * p["glow"] * 1.5
            out = 255.0 - (255.0 - out) * (1.0 - np.clip(glow / 255.0, 0, 1))
        res = img.copy()
        res[..., :3] = np.clip(out + 0.5, 0, 255).astype(np.uint8)
        if bg_mode == "transparent":
            res[..., 3] = np.clip(A * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return res


def _line_colours(src_row: np.ndarray, h_row: np.ndarray, lum_row: np.ndarray, p: dict) -> np.ndarray:
    mode = p["colour"]
    if mode == "white":
        col = np.broadcast_to(np.float32([236, 242, 250]), src_row.shape)
    elif mode == "custom":
        col = np.broadcast_to(_hex(p["line_colour"]), src_row.shape)
    elif mode == "height":
        col = _gradient(h_row * 0.85 + lum_row * 0.15, GRADIENTS[p["gradient"]][1])
    else:  # photo colours, lifted so the lines read on black
        col = src_row * 0.75 + 255.0 * 0.25 * h_row[:, None]
    return np.clip(col * p["brightness"], 0, 255).astype(np.float32)


def _draw_family(P, A, H, src, lum, p, rng, h, w, *, occlusion: bool, cols: bool) -> None:
    """Draw one family of displaced lines into P/A (in place)."""
    spacing = max(2.0, p["spacing"] * h)
    amp = p["height"] * h
    thick = p["thickness"] * h
    t_px = max(1, int(round(thick)))
    a_thin = min(1.0, thick) if thick < 1.0 else 1.0   # sub-pixel lines are drawn fainter, not thicker
    shift = 3
    mul = float(1 << shift)
    n = int(math.floor((w if cols else h) / spacing))
    fade = p["fade"]
    # seeded glitches (resolution independent: one draw per line, noise along a fixed lattice)
    tears = rng.normal(0, 1, n) * (rng.random(n) < 0.25 + 0.5 * p["tear"]) * p["tear"] * 0.05
    jit_lat = rng.normal(0, 1, (n, 97)).astype(np.float32)
    for i in range(n):
        c0 = (i + 0.5) * spacing
        if cols:  # wireframe columns: x fixed, points move up by the height
            x0 = int(min(w - 1, c0))
            hv = H[:, x0]
            ys = np.arange(h, dtype=np.float32)
            yy = ys - hv * amp
            xx = np.full(h, c0, np.float32)
            colour = _line_colours(src[:, x0], hv, lum[:, x0], p)
            alpha = (1 - fade) + fade * np.clip(hv * 1.5 + lum[:, x0] * 0.6, 0, 1)
            pts = np.stack([xx, yy], -1)
            _stroke(P, A, pts, colour, alpha * a_thin, t_px, shift, mul, None, w, h)
            continue
        y0 = int(min(h - 1, c0))
        hv = H[y0]
        xs = np.arange(w, dtype=np.float32)
        if p["tear"] > 0:
            xs_s = np.clip(xs - tears[i] * w, 0, w - 1).astype(np.int32)
            hv = hv[xs_s]
            src_row, lum_row = src[y0][xs_s], lum[y0][xs_s]
        else:
            src_row, lum_row = src[y0], lum[y0]
        yy = c0 - hv * amp
        if p["jitter"] > 0:
            j = cv2.resize(jit_lat[i:i + 1], (w, 1), interpolation=cv2.INTER_CUBIC)[0]
            yy = yy + j * p["jitter"] * spacing * 0.35
        colour = _line_colours(src_row, hv, lum_row, p)
        alpha = (1 - fade) + fade * np.clip(hv * 1.5 + lum_row * 0.6, 0, 1)
        pts = np.stack([xs, yy], -1)
        _stroke(P, A, pts, colour, alpha * a_thin, t_px, shift, mul, c0 if occlusion else None, w, h)


def _stroke(P, A, pts, colour, alpha, t_px, shift, mul, base_y, w, h) -> None:
    """Draw an anti-aliased polyline with per-point colour; optionally hide what lies under it first."""
    y_lo = int(max(0, math.floor(np.nanmin(pts[:, 1])) - t_px - 2))
    y_hi = int(min(h, math.ceil(max(np.nanmax(pts[:, 1]), base_y or 0)) + t_px + 3))
    if y_hi <= y_lo:
        return
    sh = y_hi - y_lo
    local = pts.copy()
    local[:, 1] -= y_lo
    ip = np.rint(local * mul).astype(np.int32)
    if base_y is not None:  # hidden lines: the area between this line and its baseline covers older lines
        fill = np.zeros((sh, w), np.uint8)
        poly = np.concatenate([ip, np.int32([[int((w - 1) * mul), int((base_y - y_lo) * mul)],
                                             [0, int((base_y - y_lo) * mul)]])])
        cv2.fillPoly(fill, [poly.reshape(-1, 1, 2)], 255, lineType=cv2.LINE_AA, shift=shift)
        f = fill.astype(np.float32) / 255.0
        P[y_lo:y_hi] *= (1.0 - f)[..., None]
        A[y_lo:y_hi] *= (1.0 - f)
    m = np.zeros((sh, w), np.uint8)
    cv2.polylines(m, [ip.reshape(-1, 1, 2)], False, 255, thickness=t_px, lineType=cv2.LINE_AA, shift=shift)
    cov = m.astype(np.float32) / 255.0
    if not cov.any():
        return
    # colour/alpha of the nearest point along the line (x for rows, y for columns)
    if np.ptp(pts[:, 0]) >= np.ptp(pts[:, 1]):
        idx = np.clip(np.arange(w), 0, len(pts) - 1)
        col_map = np.broadcast_to(colour[idx][None], (sh, w, 3))
        a_map = np.broadcast_to(alpha[idx][None], (sh, w))
    else:
        ys = np.clip((np.arange(y_lo, y_hi)), 0, len(pts) - 1)
        col_map = np.broadcast_to(colour[ys][:, None], (sh, w, 3))
        a_map = np.broadcast_to(alpha[ys][:, None], (sh, w))
    k = cov * a_map
    P[y_lo:y_hi] = P[y_lo:y_hi] * (1.0 - k[..., None]) + col_map * k[..., None]
    A[y_lo:y_hi] = A[y_lo:y_hi] * (1.0 - k) + k
