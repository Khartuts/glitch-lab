# Feature checklist — Glitch Lab 1.5.1

Legend

| Mark | Meaning |
|---|---|
| ✅ | Implemented and covered by automated tests (`pytest`, 335 tests, all passing on the Linux build host) |
| 👁 | Implemented and verified manually / visually (offscreen screenshots, contact sheet), no dedicated automated assertion |
| ⚠️ | Implemented but **untested** in this release (cannot be exercised on the build host) |
| ❌ | Not implemented / known limitation |

Build hosts: Linux x86-64 (Python 3.13, FFmpeg 6.1.1) and the GitHub Actions
Windows runner (Windows Server 2025, Python 3.13.17, bundled FFmpeg 8.1.3):
332 tests passed there for 1.0; for 1.1, 502 passed with 3 Linux-only tests skipped
([run 43315964432](https://github.com/Khartuts/glitch-lab/actions/runs/43315964432)), and the packaged
self-test passed for all 30 effects (Sonify with the bundled FFmpeg n8.1.3)
([run 42212319268](https://github.com/Khartuts/glitch-lab/actions/runs/42212319268)).
For 1.2: 612 tests pass on Linux; on Windows 609 passed with 3 Linux-only tests skipped, the packaged
self-test passed for all 37 effects and the presets, and the contact sheet rendered 69/69
([run 44801659803](https://github.com/Khartuts/glitch-lab/actions/runs/44801659803)).
The GUI was exercised headlessly (offscreen) on Windows; an interactive session
on a Windows 10/11 desktop has not been tested.

## Application & UI

| Feature | Status | Notes |
|---|---|---|
| Dark interface, central preview, left library, right stack/controls, bottom variations + render status | ✅ 👁 | `tests/test_ui.py`, screenshots |
| Import / Reset / Undo / Redo / Render / Export actions with shortcuts & tooltips | ✅ | |
| Zoom (wheel, Ctrl +/-), pan (middle/Space drag), fit (Ctrl+0), 100% (Ctrl+1) | 👁 | |
| Original/result draggable split (C) | 👁 | screenshot |
| Checkerboard behind transparency | 👁 | |
| Debounced preview (140 ms) | ✅ | |
| Clearly labelled reduced-resolution preview vs FULL RESOLUTION | ✅ 👁 | |
| Background workers, stale results ignored, cancellation then re-render | ✅ | `test_preview_matches_engine_and_ignores_stale`, `test_full_render_cancel_then_render` |
| Image browser with thumbnails, drag & drop import | 👁 | |
| Effect library by category, presets list, user presets | ✅ | |
| Preferences (FFmpeg path, working-size limit, cache size) | 👁 | |
| Help: user guide, shortcuts, contact sheet, self-test, FFmpeg check, log folder | 👁 | |

## Image support

| Feature | Status |
|---|---|
| Import JPEG, PNG, WebP, BMP, TIFF | ✅ |
| Animated / multipage: choose a single frame/page (dialog) | ✅ (engine) 👁 (dialog) |
| EXIF orientation | ✅ |
| Explicit sRGB working space; ICC → sRGB conversion (LittleCMS) | ✅ (synthetic Adobe RGB profile) |
| Untagged = sRGB, broken ICC fallback, CMYK, 16-bit, palette, 1-bit | ✅ |
| Explicit 8-bit conversion with notes | ✅ |
| Transparency preserved | ✅ |
| Source never overwritten; overwrite warning | ✅ (engine) 👁 (dialog) |
| Bounded memory: 64 MP working limit + downscale option, 250 MP refusal | ✅ |
| Invalid / truncated / unsupported files → clear errors | ✅ |

## Nondestructive stack

| Feature | Status |
|---|---|
| Enable/bypass, parameters, mix, reset, duplicate, remove, reorder | ✅ |
| Always rendered from the original (no cumulative degradation) | ✅ |
| Global + per-effect seeds; randomise stores the seed; previews never change seeds | ✅ |
| Channel targeting (RGB, R, G, B, luminance) | ✅ |
| Source alpha preserved by default; explicit *Affect alpha* | ✅ |
| Undo/redo of recipes only, bounded (200 entries / 64 MB), slider drags coalesced | ✅ |
| Zero strength returns input; bypass returns input; determinism | ✅ (all 20 effects) |
| Reordering changes processing order | ✅ |
| Prefix render cache (bounded LRU) | ✅ |

## Effects

| # | Effect | Status | Notes |
|---|---|---|---|
| 1 | HEX / Byte Corruption — BMP & PPM | ✅ | header protection, `DA → 0E DA`, wildcards, validation, seeded mutation (6 modes), density/region/iterations, length policies |
| 1 | HEX / Byte Corruption — JPEG scan data (experimental) | ✅ | marker/stuffing protection, bounded attempts, decode timeout, validation, failure reported (never disguised) |
| 2 | Sonify (YUV420p → A-law → FFmpeg → YUV420p) | ✅ | every filter verified to alter pixels; odd sizes; alpha; temp cleanup; cancel kills FFmpeg; missing/incompatible FFmpeg errors |
| 3 | Pixel sorting (luma/hue/sat; H, V, 2 diagonals; span length & randomness) | ✅ | |
| 4 | RGB channel displacement (wrap/clamp/mirror; RGB or YCbCr) | ✅ | |
| 5 | Scanline tearing | ✅ | |
| 6 | Block scrambling (shuffle/duplicate/rotate/offset/mixed) | ✅ | |
| 7 | Feedback accumulation | ✅ | |
| 8 | Bit-plane surgery (drop/set/invert/keep/swap/rotate/shuffle, bit depth) | ✅ | |
| 9 | Palette damage (posterise, adaptive, fixed, imported .gpl/.act/.hex/image, permutation, false colour, ordered & Floyd–Steinberg dithering) | ✅ | |
| 10 | Compression decay (real JPEG generations, downscale, shifts) | ✅ | |
| 11 | Data reinterpretation (channel order, row width, offset, planar/interleaved, gray/RGBA misreads) | ✅ | |
| 12 | Row & column drift (sine/saw/triangle/square/steps/noise) | ✅ | |
| 13 | Displacement maps (luminance, edges, noise, imported image) | ✅ | |
| 14 | Spectral damage (rfft2 bands, orientation sector, phase noise with Hermitian-safe symmetry) | ✅ | |
| 15 | Slit-scan collage | ✅ | |
| 16 | Error diffusion trails (direction, weights, gain, drift, clamp) | ✅ | next-line diffusion only (see limitations) |
| 17 | Cellular automata (B/S rules, luminance/bit-plane/noise seeds, 5 outputs) | ✅ | |
| 18 | Gray–Scott reaction-diffusion (bounded, seeded from image) | ✅ | |
| 19 | Mosaic bleed (neighbour/repeat/smear, chroma leakage, feather) | ✅ | |
| 20 | Channel cross-modulation (displace/threshold/remap/ring) | ✅ | |

### Added in 1.1

| Effect | Status | Notes |
|---|---|---|
| Text & File Injection (typed text or any file → BMP pixels, 8-bit BMP colour table, PPM, JPEG scan data, JPEG quantisation tables, raw RGB; overwrite/insert/XOR/add) | ✅ | JPEG scan injection keeps marker protection, bounded attempts, failure reported |
| Audio File Bending (WAV natively; MP3/FLAC/OGG/M4A via FFmpeg; mix/add/ring/envelope/gate; built-in beat/sweep/noise) | ✅ | FLAC decode tested through FFmpeg; MP3 depends on the bundled FFmpeg build |
| Audio Reverb Smearing (synthetic cathedral/hall/room/plate, impulse-response file, reverse reverb) | ✅ | |
| G.711 A-law codec in NumPy | ✅ | bit-exact with FFmpeg's pcm_alaw on all 256 codes / 65 536 sample values |
| Halftone Screen (mono / CMYK / RGB; round, square, line, diamond; linearised spot functions) | ✅ | ink coverage within ±1 % of the requested tone |
| CMYK Halftone Drift (wave-warped C/M screens, misregistration, plate slicing = halftone glitch hybrid) | ✅ | |
| Ben-Day Dots (pop or process inks, overlapping dot plates, solid blacks, outlines) | ✅ | |
| Voronoi Shatter Sorting (sort inside cells; vertical/horizontal/diagonal/radial; lead lines) | ✅ | colours provably stay inside their cell |
| Topographic Contour Tearing | ✅ | |
| Chromatic Aberration (lens) | ✅ | |
| VHS & CRT (tape colour bleed, tracking, noise, scanlines, phosphor masks, bloom, vignette, curvature) | ✅ | |
| Pixel sorting "between edges" | ✅ | |

### Added in 1.2 (category "Abstract & Style")

| Effect | Status | Notes |
|---|---|---|
| Kaleidoscope (radial wedges 2–48, hexagon / square mirror tiles, mirror halves; source angle/shift, zoom, edge mode) | ✅ 👁 | mirror and rotational symmetry asserted; odd mirrored segment counts are not exactly regular (as with real mirrors) |
| Psychedelic Pop (5 palettes, colour bands, cycles, echo outlines, swirl) | ✅ 👁 | at most *bands* colours without detail/outline |
| Dark Deco (5 palettes; sunburst, fan, arches, chevron; stepped panels; single/double frame) | ✅ 👁 | |
| Luminous Gradient (6 palettes, light source, halo, steps, grain) | ✅ 👁 | only the grain uses the seed |
| Y2K Clear Plastic (7 tints + custom; refraction, frost, gloss, rim, caustics, bubbles) | ✅ 👁 | |
| Corporate Futurism (grade, accent, grid floor, haze, HUD brackets, glass panels, scan lines) | ✅ 👁 | |
| Hacker Terminal (ASCII / code rain / hex dump; 5 character sets; phosphor colours or original) | ✅ 👁 | glyphs from Pillow's built-in font, identical on every platform |

### Added in 1.5 (category "Line Art")

Verified on the Windows build machine ([run 46925701951](https://github.com/Khartuts/glitch-lab/actions/runs/46925701951)):
862 tests passed (5 Linux/AI-only skipped); the packaged self-test passed all five Line Art effects with the same
result hashes as on Linux, and the packaged AI self-test passed.

| Feature | Status | Notes |
|---|---|---|
| Scanline Relief: stacked lines lifted by brightness / inverted / edges / AI depth, hidden-line removal, horizontal / vertical / wireframe grid, tearing, jitter | ✅ 👁 | `tests/test_line_art.py` |
| Topographic Contours: sub-pixel iso-lines from one band trace, index lines, level offset, terrace fill | ✅ 👁 | |
| Engraving: straight / wavy / concentric lines, bend with forms, thickness by darkness, cross-hatching | ✅ 👁 | |
| Radial Rings: push by picture, extra centres (pick on image), wobble, spiral arms | ✅ 👁 | |
| Flow Lines: evenly spaced streamlines along / across edges or swirling, turbulence, tapered ends | ✅ 👁 | |
| Shared strokes: thickness by brightness, dashes, dots (calibrated widths and dot sizes) | ✅ | |
| Shared glitches: dropped lines, broken lines, RGB split; photo / white / gradient / custom colours, glow, transparent background | ✅ | |
| Preview matches export (fixed tracing grid, resolution-independent seeds and dash lengths) | ✅ | |
| Ten Line Art presets | ✅ 👁 | |
| 1.5.1: bolder, spikier Scanline Relief defaults; *Spike size* (detail on a grid tied to the image height, a line corner at every cell, so spikes match in preview and export) | ✅ 👁 | `test_jagged_detail_has_the_same_corners_at_any_size` |
| 1.5.1: presets Photo Ridges, Acid Wireframe, Synth Tear, Vertical Static, Ice Overlay; AI depth presets Depth Ridges, Ghost Relief | ✅ 👁 | AI ones tested with the real depth model |
| 1.5.1: wireframe grid columns drawn in their own narrow window (12 MP: 40 s → 4 s, identical pixels) | ✅ | |

1.5.1 verified on the Windows build machine ([run 47062078829](https://github.com/Khartuts/glitch-lab/actions/runs/47062078829)):
872 tests passed (5 Linux/AI-only skipped); packaged self-test passed with the same hashes as on Linux.

### Added in 1.4

Verified on the Windows build machine ([run 45124476674](https://github.com/Khartuts/glitch-lab/actions/runs/45124476674)):
743 tests passed (5 Linux/AI-only skipped); the packaged self-test passed Acid Flow, its presets and all typography
styles with the bundled fonts (č ć š ž đ); the packaged AI self-test passed all eight AI effects.

| Feature | Status | Notes |
|---|---|---|
| Acid Flow: multiscale curl noise + contour + gravity + vortices + strokes, bounded semi-Lagrangian advection with exact map composition, viscosity (smoothing + damping) | ✅ 👁 | `tests/test_acid_flow.py` |
| Contour Flow, Corrosive Melt, Vortex Pools, Liquid Acid | ✅ 👁 | |
| Chromatic separation along the flow, colour ribbons, iridescence, caustic highlights, liquid chrome, corrosive edges, fine turbulence, detail retention; original or neon colours | ✅ 👁 | |
| Liquid area and protected area masks (protected pixels exactly unchanged, feathered outside), vortex points with dragging, flow strokes, freeze | ✅ | |
| Premultiplied-alpha sampling, explicit edge modes, bounded strip processing, no invalid pixels or borders | ✅ | |
| Optional SAM 2 / depth guidance using cached inference | ✅ | |
| Acid presets: Liquid Acid, Mercury Skin, Toxic Ink, Slow Dissolve, Oil Spill | ✅ 👁 | |
| Text layers in the document; text-only effect stacks; image layers can process the layers below | ✅ | |
| Fonts: bundled DejaVu (Bitstream Vera licence) and STIX (OFL), installed fonts, TTF/OTF import, per-glyph Unicode fallback, missing-font warning and substitution | ✅ | |
| Layout: wrapping, kept line breaks, alignment incl. justified, vertical alignment, fit-to-box with minimum size, overflow reported (never truncated), path text, scattered fragments, repetition, rotation, perspective, guides and snapping | ✅ 👁 | |
| Eight styles (Thrashed, Industrial, Acid / Liquid Type, Rust / Oxidised, Xerox, Cut-and-Paste, Transmission Failure, Ghost Carbon) with seeded, em-scaled damage | ✅ 👁 | `tests/test_typography.py`, `docs/typography_styles.png` |
| Readability layer, intensity, reroll, fill/outline/damage colours, per-word/line overrides, distress brush, fragment locks, backing, shadow, behind-subject mask | ✅ | |
| Typography presets, transparent typography PNG export, typography contact sheet | ✅ | |

### Added in 1.3 (category "AI Experimental", optional local AI)

| Feature | Status | Notes |
|---|---|---|
| AI engine download (pinned CPU PyTorch/transformers/diffusers wheels for Windows/Python 3.13, SHA-256 verified, unpacked into the user data folder, imported by the frozen program) | ✅ | `tests/test_ai_core.py` (synthetic wheels); real install verified by the Windows CI AI self-test |
| Model registry pinned to Hugging Face commits; per-file size + SHA-256 / git-SHA1; resumable downloads with progress and cancel; identical files shared | ✅ | |
| Clear errors for a missing engine / missing weights (with download offer), no procedural substitutes | ✅ | |
| AI jobs on a dedicated worker; preview restarts wait instead of re-running inference; superseded jobs cancelled; *Cancel AI* | ✅ | |
| Memory + disk cache of analyses and generations; preview and export share the full-resolution analysis | ✅ | |
| Generative effects wait for *Generate* in previews (work estimate shown); exports always generate | ✅ | |
| Semantic Faultlines (SAM 2.1 tiny; point prompts, multiple objects, SDF bands, fragments, skin slip, independent interior/boundary/background, gap fills) | ✅ 👁 | real-model tests when weights are present |
| Depth Mutiny (Depth Anything V2 Small; robust normalisation, slabs, accordion / inside-out / avalanche, z-buffer splatting with correct or inverted occlusion, gap fills) | ✅ 👁 | |
| Feature Contagion (DINOv2 small; special tokens excluded, exact patch mapping, chunked bounded nearest neighbours, feathered pixel transfer, generations, donor image) | ✅ 👁 | |
| Perception Breakdown (DINOv2 or SAM 2 over flip/scale/exposure views, transforms undone, invalid borders excluded, masks matched; map overlay labelled "model disagreement") | ✅ 👁 | |
| Latent Circuit Bending (SD VAE ft-MSE; posterior mean, conventions from the config, 6 mutations, region mask, baseline view) | ✅ 👁 | zero density reproduces the input exactly |
| Hallucination Scars (SD 1.5 inpainting; 4 scar shapes, depth/object guides, material plate + inpainting, exact composite outside scars, edge/interior controls, bleed, fragments) | ✅ 👁 | |
| Counterfactual Residue (SD 1.5 img2img pair with shared noise; colour + optional feature difference; 3 composition modes; displacement) | ✅ 👁 | identical prompts leave the photo unchanged |
| Recursive Misremembering (bounded chain ≤ 400 steps, prompt and seed schedules, anchor, protected region, resumable per-generation cache, 3 combination modes, save generations) | ✅ 👁 | |
| AI model revisions saved in projects (warning when they differ) | ✅ | |
| NVIDIA/AMD GPU acceleration | ⚠️ | the downloadable engine is the CPU build; AMD Radeon is not accelerated on Windows |

## Selective processing & compositing

| Feature | Status |
|---|---|
| Rectangle selection (add / subtract) | ✅ |
| Brush & eraser with size and feather | ✅ (engine raster) 👁 (painting) |
| Mask inversion, luminance-range masks | ✅ |
| Multiple layers (≥ 2), opacity, visibility, reorder | ✅ |
| Blend modes normal, multiply, screen, difference, overlay | ✅ |
| One compositing model for preview and export | ✅ |
| Mask overlay on canvas | ✅ 👁 |

## Creative exploration

| Feature | Status |
|---|---|
| Variation Grid with any count 1–64, seeded & reproducible (batch seed) | ✅ |
| Limit to selected effects (*Include in variations*), parameter locks, seed locks, intensity, per-parameter ranges (right-click a parameter label) | ✅ |
| Click restores exact recipe | ✅ |
| Favourites (saved in projects), export selected variations / favourites | ✅ |
| Named presets with real stacks (8 in 1.0, +7 in 1.1, +14 in 1.2) + 3 simple presets | ✅ |

## Projects & export

| Feature | Status |
|---|---|
| Versioned `.glab` project: managed working image + original bytes, order, params, seeds, masks, layers, favourites, embedded presets, selection, render hash | ✅ |
| Reopen reproduces full-resolution result (hash) | ✅ |
| Auxiliary files (palettes, maps) embedded in projects | ✅ |
| Damaged / foreign / newer project files rejected with messages | ✅ |
| PNG with alpha, JPEG with quality & explicit background flattening, WebP (lossy/lossless) | ✅ |
| Output dimensions, resampling, filename patterns, JSON recipe sidecar, apply recipe | ✅ |
| Batch export of variations | ✅ |
| Full-resolution export matches the full-resolution pipeline | ✅ |

## Reliability

| Feature | Status |
|---|---|
| Vectorised NumPy/OpenCV processing; chunked index arrays | ✅ |
| NaN/∞/overflow guards; bounded iterations & attempts | ✅ |
| Temp files and FFmpeg child processes cleaned up on success, failure and cancel | ✅ |
| FFmpeg via argument lists, timeout, kill on cancel | ✅ |
| Rotating log file + Log tab; short UI messages | 👁 |

## Testing, tools & packaging

| Feature | Status | Notes |
|---|---|---|
| Automated engine tests on generated fixtures | ✅ | gradients, colour bars, checkerboards, transparent image, synthetic photo |
| Contact sheet (every effect + 8 presets on 5 fixtures, failures labelled) | ✅ | Help menu or `glitchlab-cli --contact-sheet`; sample in `docs/contact_sheet.png` |
| Headless self-test (`--selftest`) and GUI smoke test (`--smoke-test`) | ✅ | |
| PyInstaller onedir spec (GUI + CLI executables, FFmpeg folder, docs, licences) | ✅ on Linux | built and verified on Linux from a scrubbed environment |
| **Windows** package build (`packaging\build_windows.ps1`) | ✅ | GitHub Actions: tests, packaged self-test (incl. Sonify), contact sheet, headless GUI smoke test |
| Windows installer (Inno Setup `packaging\installer.iss`) | ⚠️ | built in CI; installing/uninstalling not tested |
| GitHub Actions Windows workflow (build + release) | ✅ | publishes the release for the version in pyproject.toml, with versioned and stable download names |
| `fetch_ffmpeg.ps1` (BtbN LGPL 8.1, SHA-256 check) | ✅ | run in CI (FFmpeg n8.1.3) |
| FFmpeg 6.x/8.x compatibility | ✅ | 6.1.1 (Linux) and 8.1.3 (Windows); 7.x untested |

## 1.1 interface fixes

| Fix | Status | Notes |
|---|---|---|
| Variations / render-status panel directly under the preview, same width and left edge | ✅ | `test_variations_panel_aligned_with_preview` |
| Window never forced wider than the screen (elided status text, wrapping toolbars, screen-fitted first size, clamped restore) | ✅ | minimum width 756 px (was 1681 px, 2120 px with a long status message) |
| Any number of variations (1–64) | ✅ | |
| Existing file on export → Overwrite / Save as new numbered (`name_01`, `name_02` …) / Cancel, also for batch export | ✅ | |
| Long folder paths / layer names elided instead of widening the window (Windows paths cannot wrap) | ✅ | found by the layout report on the Windows runner |
| Interactive check on a real Windows desktop | ⚠️ | 1.0 was confirmed working by the user; 1.1 fixes were verified offscreen on Linux and Windows |

## Known limitations

* ❌ No high-bit-depth or linear-light processing (8-bit sRGB working space by design for 1.0).
* ❌ Error Diffusion Trails propagate error to the next line only (same-line term omitted to keep it vectorised); classic Floyd–Steinberg lives in Palette Damage.
* ❌ Reduced previews of byte-level effects (HEX, Sonify, pixel sorting, block grids) approximate the export; this is labelled in the UI.
* ❌ No video, animation, GIF export, camera, audio playback or music features (out of scope by design).
* Package size: Windows installer 113 MB, portable zip 172 MB (Qt + OpenCV).
