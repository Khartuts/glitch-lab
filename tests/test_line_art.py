"""Line Art effects: Scanline Relief, Topographic Contours, Engraving, Radial Rings and Flow Lines."""

import cv2
import numpy as np
import pytest

from glitchlab.engine import fixtures
from glitchlab.engine.effects import lineart as la
from glitchlab.engine.effects.base import REGISTRY
from glitchlab.engine.model import Document, EffectInstance
from glitchlab.engine.pipeline import render_document, render_full
from glitchlab.engine.presets import LINEART_PRESETS, apply_preset

IDS = ["scan_relief", "topo_contours", "engraving", "ripple_rings", "flow_lines"]
PLAIN = {"colour": "white", "fade": 0.0, "glow": 0.0, "background": "black"}


def run(img, eid, seed=3, mix=1.0, affect_alpha=False, **kw):
    inst = EffectInstance.create(eid, seed=seed, **kw)
    inst.mix = mix
    inst.affect_alpha = affect_alpha
    return render_full(img, Document.single([inst], 1))


def ink(img) -> float:
    return float(img[..., :3].astype(np.float32).mean())


@pytest.fixture(scope="module")
def photo():
    return fixtures.photo_like(240, 180)


# ------------------------------------------------------------------ registration
def test_line_art_category_and_shared_controls():
    for eid in IDS:
        eff = REGISTRY[eid]
        assert eff.category == "Line Art"
        names = {p.name for p in eff.params}
        assert {"thickness", "thick_by", "stroke", "dash", "dash_fill", "drop_lines", "breaks", "rgb_split", "colour",
                "brightness", "glow", "background"} <= names, eid
        assert {"Lines", "Glitch", "Colour"} <= {p.group for p in eff.params}
        d = eff.defaults()
        assert d["colour"] == "photo"                      # the user's chosen default
        if "source" in names:
            assert d["source"] == "luma"                   # height from brightness
        assert {c[0] for c in eff.param("stroke").choices} == {"solid", "dashed", "dotted"}


# ------------------------------------------------------------------ every effect
@pytest.mark.parametrize("eid", IDS)
def test_reproducible_and_valid(photo, eid):
    a = run(photo, eid).image
    b = run(photo, eid).image
    assert np.array_equal(a, b)
    assert a.dtype == np.uint8 and a.shape == photo.shape
    assert np.abs(a.astype(int) - photo.astype(int)).mean() > 5
    np.testing.assert_array_equal(a[..., 3], photo[..., 3])


@pytest.mark.parametrize("eid", IDS)
@pytest.mark.parametrize("extra", [{"stroke": "dashed"}, {"stroke": "dotted"}, {"thick_by": 0.9}, {"drop_lines": 0.6},
                                   {"breaks": 0.6}, {"rgb_split": 0.01}], ids=lambda e: next(iter(e)))
def test_stroke_and_glitch_options_change_the_lines(photo, eid, extra):
    assert not np.array_equal(run(photo, eid).image, run(photo, eid, **extra).image)


@pytest.mark.parametrize("eid", IDS)
def test_dropped_and_broken_lines_remove_ink(photo, eid):
    full = ink(run(photo, eid, **PLAIN).image)
    assert ink(run(photo, eid, drop_lines=0.5, **PLAIN).image) < full * 0.85
    assert ink(run(photo, eid, drop_lines=1.0, **PLAIN).image) < full * 0.3
    assert ink(run(photo, eid, breaks=0.6, **PLAIN).image) < full * 0.9


@pytest.mark.parametrize("eid", IDS)
def test_zero_mix_returns_the_original(photo, eid):
    assert np.array_equal(run(photo, eid, mix=0.0).image, photo)


@pytest.mark.parametrize("eid", IDS)
def test_preview_and_export_match(eid):
    full = fixtures.photo_like(480, 360)
    doc = Document.single([EffectInstance.create(eid, seed=5, stroke="dashed", breaks=0.3, thick_by=0.6)], 1)
    a = render_full(full, doc).image
    small = cv2.resize(full, (240, 180), interpolation=cv2.INTER_AREA)
    b = render_document(small, doc, scale=0.5, full_size=(480, 360), full_source=full).image
    ref = cv2.resize(a, (240, 180), interpolation=cv2.INTER_AREA)
    blur = lambda x: cv2.GaussianBlur(x[..., :3].astype(np.float32), (0, 0), 3)  # noqa: E731
    assert np.abs(blur(ref) - blur(b)).mean() < 12
    assert abs(ink(ref) - ink(b)) < 0.2 * max(ink(ref), 10)


@pytest.mark.parametrize("eid", IDS)
def test_transparent_background(photo, eid):
    extra = {"spacing": 0.025} if eid == "engraving" else {}
    out = run(photo, eid, affect_alpha=True, background="transparent", thickness=0.006, thick_by=0.0, glow=0.0,
              **extra)
    a = out.image[..., 3]
    assert a.min() == 0 and a.max() > 200            # lines on a clear background
    out2 = run(photo, eid, background="transparent")
    assert any("Affect alpha" in w for w in out2.warnings)
    np.testing.assert_array_equal(out2.image[..., 3], photo[..., 3])


# ------------------------------------------------------------------ extras
def _halves():
    img = np.zeros((180, 240, 4), np.uint8)
    img[..., 3] = 255
    img[:, :120, :3] = 50
    img[:, 120:, :3] = 210
    return img


def test_thickness_follows_brightness():
    img = _halves()
    kw = dict(PLAIN, height=0.0, occlusion=False, detail=0.0, threshold=0.0)
    flat = run(img, "scan_relief", **kw).image
    thick = run(img, "scan_relief", thick_by=1.0, **kw).image
    thin = run(img, "scan_relief", thick_by=-1.0, **kw).image
    left, right = (slice(None), slice(10, 110)), (slice(None), slice(130, 230))
    assert ink(thick[right]) > ink(flat[right]) * 1.6 and ink(thick[left]) < ink(flat[left]) * 0.8
    assert ink(thin[left]) > ink(thin[right]) * 1.6


def test_rgb_split_separates_red_and_cyan(photo):
    out = run(photo, "scan_relief", rgb_split=0.02, **PLAIN).image.astype(int)
    d = int(round(2 * 0.02 * 180))
    apart = np.abs(out[..., 0] - out[..., 1]).mean()
    assert apart > 3                                                 # red no longer sits on cyan ...
    assert np.abs(out[:, d:, 0] - out[:, :-d, 1]).mean() < apart * 0.6  # ... it is shifted to the right
    assert abs(out[..., 0].mean() - out[..., 1].mean()) < 3          # same amount of ink in each
    assert np.abs(out[..., 1] - out[..., 2]).max() == 0              # green and blue move together


def test_dashes_and_dots_keep_their_length_across_resolutions():
    """A dash pattern covers the same share of a line in a small preview and a big export."""
    shares = {}
    for h in (150, 600):
        img = np.full((h, h * 4 // 3, 4), 255, np.uint8)
        for stroke in ("solid", "dashed", "dotted"):
            out = run(img, "scan_relief", stroke=stroke, dash=0.03, dash_fill=0.5, height=0.0, occlusion=False,
                      thickness=0.006, **PLAIN).image
            shares[(h, stroke)] = ink(out)
    for stroke in ("dashed", "dotted"):
        r_small = shares[(150, stroke)] / shares[(150, "solid")]
        r_big = shares[(600, stroke)] / shares[(600, "solid")]
        assert abs(r_small - r_big) < 0.08, (stroke, r_small, r_big)
    assert 0.4 < shares[(600, "dashed")] / shares[(600, "solid")] < 0.6


def test_drawn_line_widths_are_accurate():
    for w in (0.5, 1.0, 1.7, 2.5, 4.0, 7.3, 15.0, 60.0):
        key = int(la._width_keys(np.array([w]))[0])
        draws = la._draws(key)
        t = max(tt for _s, tt in draws)
        m = np.zeros((t + 28, 200), np.uint8)
        la._paint(m, [(st, tt, la._probe_line(t)) for st, tt in draws], [])
        assert la._measure(m) == pytest.approx(w, rel=0.08, abs=0.08), w


# ------------------------------------------------------------------ tracing
def test_iso_lines_are_straight_and_sub_pixel_accurate():
    yy, xx = np.mgrid[0:80, 0:100].astype(np.float32)
    lines = la.iso_lines((xx + 0.37) / 10.0, min_len=4)
    assert len(lines) == 9                                           # F crosses 1 .. 9
    for pts, closed, level in lines:
        assert not closed
        np.testing.assert_allclose(pts[:, 0], level * 10 - 0.37, atol=0.05)
        assert pts[:, 1].min() < 1 and pts[:, 1].max() > 78         # reaches both image edges


def test_iso_lines_trace_closed_rings():
    yy, xx = np.mgrid[0:120, 0:120].astype(np.float32)
    r = np.hypot(xx - 60.2, yy - 59.7)
    lines = la.iso_lines(r / 9.0, min_len=4)
    rings = [(pts, lv) for pts, closed, lv in lines if closed]
    assert len(rings) == 6                                           # radii 9 .. 54 fit inside
    for pts, lv in rings:
        rr = np.hypot(pts[:, 0] - 60.2, pts[:, 1] - 59.7)
        assert np.abs(rr - 9.0 * lv).max() < 0.15


def test_flow_lines_keep_their_distance():
    lum = la.luminance(fixtures.photo_like(320, 240)).astype(np.float32)
    p = REGISTRY["flow_lines"].coerce_params({"spacing": 0.03})
    lines = la.flow_streamlines(lum, p, np.random.default_rng(4))
    assert len(lines) > 20
    dsep = 0.03 * 240
    for k in range(0, len(lines), max(1, len(lines) // 8)):
        others = np.zeros((240, 320), np.uint8)
        for j, (pts, *_rest) in enumerate(lines):
            if j != k:
                cv2.polylines(others, [np.rint(pts).astype(np.int32).reshape(-1, 1, 2)], False, 255, 1)
        dist = cv2.distanceTransform(255 - others, cv2.DIST_L2, 5)
        pts = lines[k][0]
        d = dist[np.clip(np.rint(pts[:, 1]).astype(int), 0, 239), np.clip(np.rint(pts[:, 0]).astype(int), 0, 319)]
        assert d.min() >= 0.3 * dsep - 1.5


def test_flow_lines_are_the_same_for_any_render_size():
    big = fixtures.photo_like(1280, 960)
    small = cv2.resize(big, (320, 240), interpolation=cv2.INTER_AREA)
    p = REGISTRY["flow_lines"].coerce_params({})
    la_big = la.flow_streamlines(la.luminance(la._resize_long(big, la.ANALYSIS)).astype(np.float32), p,
                                 np.random.default_rng(1))
    la_small = la.flow_streamlines(la.luminance(la._resize_long(small, la.ANALYSIS)).astype(np.float32), p,
                                   np.random.default_rng(1))
    assert abs(len(la_big) - len(la_small)) <= 0.15 * len(la_big)


# ------------------------------------------------------------------ effect specifics
def test_scanline_occlusion_hides_lines_behind(photo):
    kw = dict(PLAIN, height=0.15)
    assert ink(run(photo, "scan_relief", occlusion=True, **kw).image) < ink(run(photo, "scan_relief", occlusion=False,
                                                                                  **kw).image)
    for d in ("vertical", "grid"):
        assert not np.array_equal(run(photo, "scan_relief").image, run(photo, "scan_relief", direction=d).image)


def test_topographic_index_lines_and_terraces(photo):
    base = run(photo, "topo_contours", **PLAIN).image
    assert ink(run(photo, "topo_contours", index_every=0, **PLAIN).image) < ink(base)
    terr = run(photo, "topo_contours", terraces=1.0, **PLAIN).image
    assert ink(terr) > ink(base) + 20


def test_engraving_patterns_and_hatching(photo):
    outs = [run(photo, "engraving", pattern=pt).image for pt in ("lines", "waves", "circles")]
    assert not np.array_equal(outs[0], outs[1]) and not np.array_equal(outs[0], outs[2])
    # dark ink on paper: more hatching means a darker picture
    assert ink(run(photo, "engraving", hatch=0.6).image) < ink(run(photo, "engraving", hatch=0.0).image)
    # thickness follows darkness: the shadows hold more ink than the highlights
    img = _halves()
    out = run(img, "engraving", hatch=0.0).image
    assert ink(out[:, 10:110]) < ink(out[:, 130:230]) - 25


def test_radial_ring_centres_and_spirals(photo):
    base = run(photo, "ripple_rings").image
    assert not np.array_equal(base, run(photo, "ripple_rings", centres=[[0.2, 0.3, 1, 1]]).image)
    for arms in (1, 2):
        spiral = run(photo, "ripple_rings", arms=arms, **PLAIN).image
        assert ink(spiral) > 5 and not np.array_equal(spiral, base)


def test_flow_line_modes(photo):
    outs = [run(photo, "flow_lines", follow=m).image for m in ("along", "across", "swirl")]
    assert not np.array_equal(outs[0], outs[1]) and not np.array_equal(outs[0], outs[2])


# ------------------------------------------------------------------ presets
@pytest.mark.parametrize("preset", LINEART_PRESETS, ids=lambda p: p["name"])
def test_line_art_presets_render(photo, preset):
    out = render_full(photo, apply_preset(Document.new(1), preset)).image
    assert np.abs(out.astype(int) - photo.astype(int)).mean() > 5
    for fx in preset["stack"]:
        assert set(fx["params"]) <= {p.name for p in REGISTRY[fx["effect"]].params}


# ------------------------------------------------------------------ 1.5.1: the first-draft relief look
def test_scanline_relief_defaults_give_the_bold_spiky_look():
    d = REGISTRY["scan_relief"].defaults()
    assert d["thickness"] == pytest.approx(0.0022)            # bold lines, as in the first sample sheet
    assert d["grain"] == pytest.approx(0.002) and d["detail"] == pytest.approx(0.45)
    for eid in IDS[1:]:
        assert "grain" not in {p.name for p in REGISTRY[eid].params}


def test_spike_size_changes_the_lines(photo):
    base = run(photo, "scan_relief", **PLAIN).image
    coarse = run(photo, "scan_relief", grain=0.01, **PLAIN).image
    assert not np.array_equal(base, coarse)
    flat = run(photo, "scan_relief", detail=0.0, **PLAIN).image                 # no detail: spike size is moot
    assert np.array_equal(flat, run(photo, "scan_relief", detail=0.0, grain=0.01, **PLAIN).image)


def test_jagged_detail_has_the_same_corners_at_any_size():
    """The spikes live on a grid tied to the image height and every line has a corner at every grid cell, so the
    preview and the export draw the same spikes with the same tips."""
    big = fixtures.photo_like(1600, 1200)
    small = cv2.resize(big, (400, 300), interpolation=cv2.INTER_AREA)
    p = REGISTRY["scan_relief"].coerce_params({"grain": 0.01, "detail": 1.0})
    rb, rs = la._Relief.build(big, p, None), la._Relief.build(small, p, None)
    assert rb.F.shape == rs.F.shape == (100, 133)
    for rel in (0.3, 0.55, 0.8):
        profiles = []
        for R, (w, h) in ((rb, (1600, 1200)), (rs, (400, 300))):
            X, u, hv = R.row(int(rel * h))
            assert np.all(np.diff(X) > 0)
            cx = (np.arange(133) + 0.5) * w / 133 - 0.5
            cx = cx[(cx > 0) & (cx < w - 1)]
            assert np.abs(X[None, :] - cx[:, None]).min(axis=1).max() < 0.06    # a corner at every cell
            profiles.append(np.interp(cx, X, hv))
        diff = np.abs(profiles[0] - profiles[1])
        assert diff.mean() < 0.02 and diff.max() < 0.12, (rel, diff.mean(), diff.max())


def test_line_tearing_moves_the_corners_with_the_picture(photo):
    p = REGISTRY["scan_relief"].coerce_params({"grain": 0.01})
    R = la._Relief.build(fixtures.photo_like(800, 600), p, None)
    X0, u0, h0 = R.row(300)
    X1, u1, h1 = R.row(300, 37.0)
    np.testing.assert_allclose(np.interp(X0[100:600] + 37.0, X1, h1), h0[100:600], atol=0.02)


def test_line_art_ai_presets_are_marked():
    from glitchlab.engine.presets import BUILTIN_PRESETS, LINEART_AI_PRESETS, is_ai_preset

    assert {p["name"] for p in LINEART_AI_PRESETS} == {"Depth Ridges", "Ghost Relief"}
    for preset in LINEART_AI_PRESETS:
        assert is_ai_preset(preset) and preset["models"] == ["depth"] and preset in BUILTIN_PRESETS
        for fx in preset["stack"]:
            assert fx["params"]["source"] == "depth"
            assert set(fx["params"]) <= {p.name for p in REGISTRY[fx["effect"]].params}
