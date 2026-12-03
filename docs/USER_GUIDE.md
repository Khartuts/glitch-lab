# Glitch Lab — User Guide

Glitch Lab turns photographs into glitch art. You never edit your photo
directly: you build a **recipe** (a stack of effects with settings and random
seeds) that is always re-applied to the untouched original. Your source file
is never overwritten.

## 1. The window

| Area | What it does |
|---|---|
| **Centre** | Large preview. Wheel = zoom, middle-drag or Space+drag = pan, double-click = fit. The label at the top left tells you whether you see a **reduced preview** (orange) or the **full resolution** render (cyan). |
| **Left: Library** | *Images*: thumbnails of the current folder (double-click to import). *Effects*: all effects by category (double-click to add). *Presets*: ready-made stacks. |
| **Right: Stack** | The effect stack of the selected layer (top runs first) and the controls of the selected effect. |
| **Right: Layers & Mask** | Layers, blend modes, opacity, and the selection mask tools. |
| **Under the preview** | Render status (progress, **Cancel**), the **Variations** grid, **Favourites** and the **Log**. Drag the divider between the preview and this panel to give the thumbnails more room. |

## 2. Your first glitch (2 minutes)

1. **Import** (Ctrl+O) a JPEG, PNG, WebP, BMP or TIFF — or drop it on the window.
   For animated/multipage files you are asked which frame/page to use.
2. Double-click **Pixel Sorting** in the Effects list. The preview updates.
3. Drag the **Lower threshold** slider. Only pixels whose brightness is inside
   the threshold interval are sorted.
4. Add **Scanline Tearing**, then press **R** to give it a new random seed.
   Press **C** to compare original and result; drag the divider.
5. Press **F5** (Render) to see the full-resolution result.
6. **Export** (Ctrl+E): choose PNG (keeps transparency), JPEG (pick a background
   colour for transparent areas) or WebP, the size and the file name pattern.
   Tick *Write JSON recipe* to save the exact settings next to the image.
   If a file with that name already exists you choose: **Overwrite** it, or
   **Save as new** — the new image gets the next free number (`name_01.png`,
   `name_02.png` …) and the old one is kept.

## 3. Working with the stack

* Each effect has **Enabled** (bypass, key **B**), **Mix** (strength; 0% = no
  effect), **Reset**, **Duplicate** (Ctrl+D) and **Remove** (Del).
* Drag effects in the list (or Ctrl+Up/Down) to reorder: order matters!
* **Channels**: apply an effect to all colours, one channel, or only
  luminance (keeps the colours, damages the brightness).
* **Affect alpha**: by default transparency is preserved. Tick this to let
  geometric effects move transparency too.
* **Seed**: effects with randomness store a seed. The same seed always gives
  the same result. 🎲 / **R** stores a new seed. The **global seed** in the
  toolbar (Ctrl+R to randomise) is combined with every effect's seed.
* Double-click a parameter's name to reset just that parameter.
* **Undo/Redo**: Ctrl+Z / Ctrl+Y. A slider drag is one undo step.

## 4. Data-bending effects explained

* **HEX / Byte Corruption** really encodes the image as a BMP, PPM or JPEG
  file and edits its bytes. *Search hex* `DA` and *Replace with* `0E DA`
  inserts a byte before every chosen `DA`, shifting everything after it — the
  classic diagonal colour tear. Headers are protected so the file still
  opens. JPEG mode is experimental; if every attempt produces an undecodable
  file you get a clear error (the effect is skipped in the preview) instead of
  a fake result.
* **Sonify** treats the pixel bytes as an audio recording and runs real
  FFmpeg audio filters on them: echo, phaser, flanger, tremolo, bit crusher,
  EQ and filters. Nothing is ever played. Needs FFmpeg (bundled; see
  *Help › Check FFmpeg*).
* **Text & File Injection** — the databending you would otherwise do in a
  hex or text editor. Type text (lyrics, GPS coordinates, a poem) *or* choose
  **any file** (a .txt, a .wav or .mp3, a PDF …): its raw bytes are written
  into the encoded image and the decoder misreads them. Choose where:
  - *BMP pixel data* with **Insert** → shifted scanlines and diagonal tears;
    **Overwrite / XOR / Add** → blocks of noise and neon colour.
  - *8-bit BMP colour table* → the whole palette is remapped (XOR gives neon).
  - *JPEG quantisation tables* → blocky, posterised, neon compression.
  - *JPEG scan data* (experimental) → smeared, broken blocks.
  - *PPM* or *raw RGB bytes* → stripes and colour-channel rotation.
  *Injections* sets how many pieces are pasted and *Bytes per injection* how
  big each piece is; the file is read piece by piece, so a long song spreads
  through the whole image.
* **Audio File Bending** — load your own sound (WAV directly; MP3, FLAC, OGG,
  M4A via the bundled FFmpeg) or use the built-in beat, and bend the pixels
  with it: *Mix*, *Add*, *Ring modulate*, *Envelope follower* (the music's
  loudness pumps the image) or *Gate* (loud parts replace pixels).
* **Audio Reverb Smearing** — the Audacity "reverb on a raw photo" trick:
  pixels pass through a cathedral, hall or room reverb (or your own
  impulse-response file), so highlights cast ghostly echoes. *Reverse reverb*
  makes the ghosts appear before the highlights.
* **Compression Decay** saves the image as JPEG over and over.
* **Data Reinterpretation** reads the raw bytes with the wrong row width,
  channel order or layout.

## 4b. Print, analog and geometry effects

* **Halftone Screen** — dots that are large in shadows and tiny in
  highlights: mono, CMYK colour halftone (classic screen angles) or RGB dots;
  round, square, line or diamond dots.
* **CMYK Halftone Drift** — separate cyan, magenta, yellow and black dot
  plates; a wave warps only the chosen plates (cyan + magenta by default) so
  the overlapping screens shimmer with moiré. *Misregistration* shifts plates
  out of alignment and *Plate slicing* tears bands of single plates sideways
  — the "Halftone Glitch Hybrid".
* **Ben-Day Dots** — Lichtenstein-style flat areas of uniform dots (pop
  red/yellow/blue or process CMY), solid blacks and inked outlines.
* **Voronoi Shatter Sorting** — the image breaks into glass-like cells whose
  colours are sorted dark to light; *Lead lines* draw the stained-glass frame.
* **Topographic Contour Tearing** — brightness becomes contour rings; every
  n-th ring slides sideways like a tectonic plate.
* **Pixel Sorting** — besides brightness/hue/saturation thresholds, *Between
  edges* sorts the runs between detected edges for long melting streaks.
* **RGB Channel Displacement** shifts colour channels; **Chromatic
  Aberration (lens)** adds lens-like colour fringes that grow towards the edges.
* **VHS & CRT** — smeared tape colour, tracking errors, static, scanlines,
  phosphor mask, bloom, vignette and screen curvature.

## 4c. Abstract & style effects (new in 1.2)

These turn a photo into a graphic style rather than "breaking" it. They work
on any image; try them on top of other effects or mix them with *Mix*.

* **Kaleidoscope** — real mirror symmetry. *Radial wedges* folds the image
  into any number of segments (2–48) around a centre; *Hexagon tiles* and
  *Square mirror tiles* repeat a mirrored cell over the whole picture;
  *Mirror halves* copies the left/right or top/bottom half (or all four
  quadrants). *Source angle* and *Source shift* choose which part of the
  photo feeds the mirrors, *Zoom* magnifies it. Even segment counts give a
  perfectly regular pattern; odd counts give a slightly irregular one, just
  like a real mirror kaleidoscope.
* **Psychedelic Pop** — 60s/70s poster look: brightness becomes flat bands
  coloured from a palette (rainbow, candy, seventies, acid, lava), with echo
  outlines between bands and an optional whirlpool *Swirl*.
* **Dark Deco** — Art Deco in black and metal: the photo is graded into a
  dark base with gold, brass, champagne or silver highlights, overlaid with a
  sunburst, fan, arches or chevrons, stepped panels and a single or double
  frame.
* **Luminous Gradient** — soft, glowing light-field posters (in the spirit of
  Koichi Sato's gradients): the photo is abstracted into smooth gradients
  around a radiant light source. *Steps* turns the smooth light into gentle
  bands; *Grain* adds a fine print texture (the only random part).
* **Y2K Clear Plastic** — glossy translucent "jelly" plastic like late-90s
  gadgets: the image's light and shade become a smooth bulging surface that
  refracts and tints what is behind it, with specular hotspots, a rim light,
  caustic glints and bubbles. Pick Bondi blue, tangerine, grape, lime,
  strawberry, ice, graphite or your own colour.
* **Corporate Futurism** — moody, cold corporate sci-fi: a navy/steel colour
  grade with a cyan accent, a perspective grid floor, haze, HUD brackets and
  frosted glass panels. Every overlay can be switched off.
* **Hacker Terminal** — the image drawn with characters on a phosphor
  screen: *ASCII art*, *Code rain* (falling streams that light up where the
  photo is bright) or *Hex dump* (a real hex dump of the image bytes, or of
  your own *Text*). Green, amber, cyan, white, red or the photo's own colours.
  Put **VHS & CRT** after it for an old monitor.

## 4e. Acid Flow (new in 1.4)

The photograph liquefies into flowing, psychedelic material. *Behaviour*:
**Contour Flow** (liquid travels along the subject's edges), **Corrosive
Melt** (bright areas — or your *Liquid area* — dissolve into branching streams
and drips), **Vortex Pools** (whirlpools pull details into spirals) and
**Liquid Acid** (all at once, stronger). Controls are grouped into
*Movement*, *Material* and *Colour*:

* Movement: flow strength and direction, gravity, turbulence (scale, detail),
  vortex count / size / rotation, contour attraction, melt threshold,
  viscosity, advection steps. **Vortex centres** — *Pick on image*, left-click
  = anticlockwise, right-click = clockwise, drag a centre to move it. **Flow
  strokes** — draw on the image; the liquid follows the direction you drew.
  **Liquid area** / **Protected area** — paint where the image may melt and
  what must stay exactly unchanged (the edge is feathered outside it).
  **Freeze flow** keeps the current flow while you adjust colour and material.
* Material: source-detail retention (keeps the subject recognisable), fine
  turbulence, liquid chrome, corrosive edges, caustic highlights.
* Colour: original colours or optional neon colourisation (palettes),
  colour ribbons (palette compression), chromatic separation along the flow,
  iridescence.
* Optional AI guidance (needs the local AI models): let the subject melt while
  the background stays, let it spill outward, or vary the movement with depth.

This is artistic flow advection, not a fluid simulation. Presets: **Liquid
Acid**, **Mercury Skin**, **Toxic Ink**, **Slow Dissolve**, **Oil Spill**.

## 4f. Lyrics / glitch typography (new in 1.4)

1. Choose **Layer › Add text layer** (or *T＋* in Layers & Mask, or *Add text
   layer* in the **Text** tab).
2. Paste your lyrics into the text editor — the preview updates while you
   type. The words, punctuation, Unicode letters (č ć š ž đ …) and your line
   breaks are stored exactly as typed; nothing is ever rewritten or cut.
3. Arrange: press *Move / resize on canvas* and drag the box (corners resize,
   the round handle rotates; it snaps to the centre lines and the dashed safe
   margins), or type exact values. Several text boxes can share a layer.
4. Layout: font (installed fonts, the bundled DejaVu / STIX families, or
   *Import…* a TTF/OTF), size, tracking, line spacing, alignment (left, centre,
   right, justified), automatic wrapping, *Keep my line breaks*, *Fit text to
   the box* with a readable minimum size, perspective. If the text does not
   fit, a warning appears — the extra lines are drawn outside the box, never
   dropped. Layout presets: small corner block, large central statement, tall
   stacked lines, full-page lyric sheet, scattered fragments, repeated text
   texture, words along a path (click the path points with *Pick on image*).
5. Style — each one is its own processing recipe applied to the real glyphs:
   **Thrashed** (scratches, ink loss, chipped edges, offset impressions),
   **Industrial** (stencil cuts, uneven pressure, slices, label plate),
   **Acid / Liquid Type** (flowing letters, chromatic outlines, iridescent
   fill, liquid bridges), **Rust / Oxidised** (corrosion, pits, flaking,
   metallic light; orange, dark iron or verdigris), **Xerox** (copy
   generations, threshold drift, toner dropout, bleed, misaligned copies),
   **Cut-and-Paste** (per-word fonts, papers, torn edges, rotations — lock the
   fragments you like before rerolling), **Transmission Failure** (slices,
   dropouts, pixel blocks, RGB impressions; decorative character substitution
   is off by default and never changes your text) and **Ghost Carbon** (faded
   echoes with blur and erosion). *Style intensity* 0 gives clean letters;
   *Reroll* draws new damage; *Preserve readability* keeps a clean copy under
   the damaged letters (an artistic control, not a guarantee); *Distress only
   here* limits damage to a painted area; *Overrides* give single words or
   lines their own style.
6. Colours: fill, outline, damage colour, opacity, shadow and an optional
   contrast backing behind the box or each line. The layer's blend mode
   (normal, multiply, screen, difference, overlay) is in Layers & Mask.
7. *Place behind the subject*: paint the subject mask by hand, or (with the
   local AI models) click the subject; refine it with the brush.
8. Effects added to a **text layer's** stack process only the text. To glitch
   photo and text together, add an image layer above it and tick *Process the
   layers below*.
9. Export the finished picture as usual, or **File › Export typography
   (transparent PNG)** for the lettering alone. *Save this look…* stores a
   reusable typography preset. Projects keep the text, fonts (by name), layout,
   styles, masks and seeds; a missing font is reported on opening with a choice
   of replacement. Fonts are referenced, not embedded — check a font's licence
   before distributing it.

## 4g. Line Art (new in 1.5)

The picture is redrawn from lines. Five effects share one set of controls:

* **Scanline Relief** — the analogue scan-line synthesizer look: stacked lines
  on black, each lifted by the brightness underneath, so faces rise out of the
  lines like a relief. *Hide lines behind* makes front lines cover the lines
  behind them (a 3D ridge plot). Horizontal, vertical or a wireframe grid;
  *Line tearing* and *Signal jitter* add analogue faults. *Jagged detail* turns
  fur, hair and eyes into spikes; **Spike size** (new in 1.5.1) sets how wide
  the spikes are: small values give fine, hairy lines, large values coarse,
  blocky ridges. Since 1.5.1 the default lines are bolder and spikier (the look
  of the first sample sheet).
* **Topographic Contours** — contour lines of brightness, like a map; every Nth
  line is a heavier index line, *Level offset* slides the lines along the slope
  and *Terrace fill* paints the bands between them with gradient colours.
* **Engraving** — banknote-style parallel lines (straight, wavy or concentric)
  that swell in the shadows and bend with the forms; *Cross-hatch below* adds
  crossing lines in the darkest areas. Defaults to ink on banknote paper.
* **Radial Rings** — ripple rings around a centre, pushed outward by bright
  areas. *Extra centres* (Pick on image) add more ring centres that interfere;
  *Wobble* makes the rings wavy; *Spiral arms* turns them into a spiral.
* **Flow Lines** — evenly spaced streamlines that follow the edges of the
  picture (or cross them, or swirl), like a pen drawing of a flow field.

Height (lift, contours, push, bend) comes from **brightness** by default; you
can switch to inverted brightness, edges or the optional AI depth. Shared
controls:

* *Line thickness* and **Brightness → thickness** — positive values draw thicker
  lines where the picture is bright, negative values where it is dark (this is
  what makes Engraving work). *Stroke*: solid, **dashes** or **dots** (dots grow
  with the thickness, giving a halftone look).
* Glitch: **Dropped lines** (whole lines go missing), **Broken lines** (gaps
  torn into the lines) and **RGB split** (red and cyan copies pushed apart).
* Colour: **photo colours** (default), white, a height gradient or a custom
  colour; line brightness, *Fade with tone*, glow, and a black, dimmed-photo,
  coloured or transparent background (transparent needs *Affect alpha*).

All sizes are fractions of the image height and the lines are traced on a
fixed grid, so the preview shows the same lines as the export. Presets:
**Ridge Portrait**, **Neon Ridgelines**, **Broken Signal**, **Wireframe
Terrain**, **Photo Ridges**, **Acid Wireframe**, **Synth Tear**, **Vertical
Static**, **Ice Overlay**, **Topo Map**, **Banknote Portrait**, **Halftone
Rings**, **Sonar Spiral**, **Ink Flow**, **Dashed Current** (examples:
`docs/line_art.jpg`). Two more, **Depth Ridges**
and **Ghost Relief**, lift the lines by AI depth, so whole subjects rise as
smooth silhouettes; they need the optional AI engine and the depth model
(section 4d).

## 4d. Local AI effects (new in 1.3, category "AI Experimental")

Eight experimental effects use small neural networks that run **on this
computer** (nothing is uploaded). They are optional:

1. **AI › Install AI engine…** downloads PyTorch, transformers and diffusers
   (about 165 MB, once). With an AMD Radeon or Intel graphics card the effects
   run on the processor; an NVIDIA card is used when *Preferences › AI effects
   run on* allows it and the engine supports it.
2. **AI › Models…** lists every model with its size and licence. Download only
   what you need — an effect that is missing a model says so and offers the
   download. Models are pinned to fixed revisions and verified by checksum.
3. Use the effects like any other. Their analysis (segmentation, depth,
   features, generations) is computed once and cached, so changing styling
   sliders is instant; the preview and the full-resolution export share it.
   The **AI** bar under the render bar shows progress and has *Cancel AI*.

Analysis effects (fast; run automatically):

* **Semantic Faultlines** (SAM 2) — press *Pick on image* and click the object
  (right-click excludes an area, *New object* starts another object). The
  object's boundary splits into irregular concentric bands which crack into
  fragments; each fragment moves, rotates and colour-separates on its own.
  *Discontinuity* decides whether the outline shatters or forms a smooth halo.
  *Skin slip* moves the inside of the object while its silhouette stays; the
  interior, the boundary and the background each have their own setting.
  Gaps can be transparent (needs *Affect alpha*), stretched edge pixels or a
  colour. *Show › Object mask* checks the selection.
* **Depth Mutiny** (Depth Anything V2) — the estimated depth is cut into slabs
  that fold (*Accordion*), turn inside out or slide (*Avalanche*). *Inversion*
  reverses the order of some slabs, *Collision* chooses correct or inverted
  occlusion, and gaps are filled by stretching, mirrored fragments,
  transparency or a colour. The depth is an artistic guess, not real geometry.
* **Feature Contagion** (DINOv2) — patches are replaced by *real pixels* from
  distant patches that look similar to the model (or deliberately dissimilar
  ones), blended with feathered edges and optionally spreading for several
  generations. An optional *donor image* supplies the patches instead (it is
  saved inside projects). Feature similarity is not object recognition.
* **Perception Breakdown** (DINOv2 or SAM 2) — the model looks at slightly
  mirrored, zoomed, brighter and darker copies; where its answers disagree
  (the *model disagreement* map — not a confidence measure) the image tears,
  splits colour channels, repeats patches or sorts pixels. Show the map as an
  overlay to see what drives it.

Generative effects (Stable Diffusion; slow on a processor):

These show an estimate of the work (number of denoising steps and time) and
do **not** run on every preview change: press **Generate** in the effect panel
(or tick *Generate automatically*). Exports always generate. Results are
cached on disk, so re-composing them, reopening the project or exporting is
immediate. Repeatability is aimed at the same computer and software; diffusion
output can differ slightly between different machines.

* **Latent Circuit Bending** (SD VAE, fairly fast) — damages the image's latent
  tensor: tile swaps, offsets, channel permutation, amplification,
  quantisation, seeded noise. *Show › Baseline* displays the undamaged VAE
  reconstruction so you can tell normal reconstruction loss from intentional
  damage. Paint a *Mutation region* to restrict it.
* **Hallucination Scars** (SD 1.5 Inpainting) — cracks, broken scanlines,
  contour ribbons or rectangular wounds reveal the material in your prompt,
  e.g. "oxidised copper circuitry embedded in cracked porcelain", "black liquid
  chrome with tangled luminous fibres" or "photocopied botanical tissue and
  fractured glass". Outside the scars the photo stays exactly unchanged (unless
  you add *Edge bleed* or *Displaced fragments*). Scars can follow depth edges
  or object boundaries. If the model is missing, the effect reports it; it
  never fakes the material procedurally.
* **Counterfactual Residue** (SD 1.5) — two prompts ("frozen ceramic" /
  "molten organic metal") produce two versions from the same noise; fragments
  of both appear where they disagree (hard fragments, contour bands or
  strips). *Generation strength* controls how far the versions go,
  *Residue visibility* how much of them you see. An artistic comparison, not an
  explanation of the model's reasoning.
* **Recursive Misremembering** (SD 1.5) — the image is regenerated again and
  again at low strength from its previous version, with an optional original
  anchor, a prompt schedule (one prompt per line) and a protected region that
  is restored after every generation. Selected generations are combined by
  contour bands, a patch mosaic or disagreement masks. Generations are cached
  one by one: cancelling keeps the finished ones and the next run continues.
  *AI › Save intermediate generations…* writes them as PNG files.

## 5. Selective processing: layers and masks

The default document has two layers: **Original** (bottom) and **Glitch**
(top, where your effects go). Each layer renders its own stack from the
original image.

* Lower the Glitch layer's **Opacity** to mix original and processed images,
  or choose a **Blend mode**: normal, multiply, screen, difference, overlay.
* **Add layers** (Ctrl+Shift+N) for different effects in different areas.
* **Mask tools** (Layers & Mask tab, or keys): **M** rectangle (right-drag
  subtracts), **P** brush, **E** eraser, **H** back to pan. `[` and `]`
  change the brush size. **Feather** softens edges, **Invert** flips the
  selection, **Luminance range** limits the layer to dark or bright parts of
  the original. The pink tint shows the *unselected* area.

## 6. Exploring: Variation Grid and favourites

1. Open the **Variations** tab, type any **Count** from 1 to 64 and choose an **Intensity**.
2. Click **Generate** (G). Each thumbnail is a complete recipe.
3. **Click** a thumbnail to restore exactly that recipe (undoable).
   Ctrl/Shift-click to select several, then **★ Favourite** or
   **Export selected…** (full resolution, with JSON recipes).
4. Control what may change: untick *Include in variations* on an effect, click
   **lock** next to a parameter, or lock an effect's seed. The *Batch seed*
   makes a variation set reproducible.

## 7. Presets

Double-click a preset to replace the selected layer's stack (right-click to
append). Built-in: Broken Broadcast, Acid Chromatic, Industrial Decay,
Corrupted Memory, Spectral Ghost, Scanner Failure, Digital Rust,
Photocopier Meltdown, Pop Art Misprint, Comic Moiré, VHS Night, Stained Glass
Meltdown, Cathedral Ghosts, Lyric Injection, Tectonic Portrait, and (new in 1.2)
Kaleidoscope Bloom, Acid Kaleidoscope, Psychedelic Pop Ad, Candy Pop Ad, Dark
Deco, Emerald Deco Fan, Luminous Poster, Dawn Gradient Poster, Y2K Clear
Plastic, Tangerine Jelly, Moody Corporate Futurism, Hackers, Mainframe ASCII
and Hex Dump Portrait, and (new in 1.3, need the local AI models) Faultline
Portrait, Shattered Silhouette, Depth Riot, Accordion Street, Contagion Bloom,
Dissimilar Invasion, Perception Static, Latent Rot, Copper Scars, Chrome
Scanline Wounds, Ceramic vs Metal and Fading Memory, (new in 1.4) the Acid Flow presets, and (new in 1.5)
Ridge Portrait, Neon Ridgelines, Broken Signal, Wireframe Terrain, Topo Map, Banknote Portrait, Halftone
Rings, Sonar Spiral, Ink Flow and Dashed Current, plus a few simple ones. *Save stack as preset…* stores
your own (marked ★).

## 8. Projects

**Save project** (Ctrl+S) writes a `.glab` file containing a managed copy of
the image, all layers, stacks, seeds, masks, favourites and view settings.
Reopening it (Ctrl+Shift+O) reproduces the same full-resolution result.
*Render › Verify project render* checks this against the saved hash.

## 9. Preview vs. final render

For speed the preview is computed on a reduced copy (choose its size in the
toolbar). Sizes such as offsets and tile sizes are scaled so it looks like the
final image, but byte-level effects (HEX, Sonify, pixel sorting) can differ in
detail. **Render (F5)** and **Export** always use full resolution.
Heavy renders run in the background — press **Esc** or *Cancel* at any time.

## 10. Troubleshooting

* *"FFmpeg is required…"* — Sonify needs `ffmpeg.exe`. The Windows package
  includes it in the `ffmpeg` folder; otherwise set it in *Edit › Preferences*.
* *Huge photos* — images over the working limit (64 MP by default) can be
  imported as a downscaled working copy. Change the limit in Preferences.
* *Something failed* — the effect is marked ⚠ in the stack with an
  explanation, and details are in the **Log** tab and in the log file
  (*Help › Open log folder*).
* *Contact sheet* — *Help › Generate effect contact sheet…* renders every
  effect and preset on test images, labelling anything that fails.
