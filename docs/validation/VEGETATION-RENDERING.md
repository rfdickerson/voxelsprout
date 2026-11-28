# Oblivion billboard preview verification — 2026-11-28

Scope: explicit Phase 3 preview using TREE dimensions and original billboard
textures. No new procedural SPT generation or spline interpretation.

## Executed checks

- Optimized legacy runtime (`odai`), importer tests and Vulkan smoke built.
- Bethesda importer regression passed. It covers preview geometry, original
  instance identity/transform/scale, billboard cutout flags, zero wind, no
  collision, invalid dimensions and missing texture rejection.
- Vulkan smoke passed in 19.99 seconds. The new fixture goes through VFS, cell
  building, packed scene upload and actual frame capture. It observed 5,768
  colored texture pixels, exceeding the minimum of 200; no Vulkan validation
  errors appeared in the log. Synthetic capture: `/tmp/aether-billboard-preview.ppm`.
- Focused production billboard builder passed ASan/UBSan with leak detection,
  including invalid/nonfinite dimensions, vertex/index bounds and zero wind.
- Aether Debug and ASan/UBSan suites each passed 16/16 tests. These retain existing
  SPT decoding, TREE source provenance and load-order regression coverage.

The navigation helper reported its map stale relative to current CMake; validation
used explicit build targets and exact CTest names instead of rewriting unrelated
navigation metadata. Existing legacy compiler warnings remain.

## Installed-data check

A bounded Xvfb capture used the installed Oblivion data and cinematic profile:

```sh
ODAI_OBLIVION_TREE_BILLBOARDS=1 \
ODAI_FNV_SPAWN_POS=-193100,450,33000 \
ODAI_FNV_YAW=-136.3 ODAI_FNV_PITCH=9 ODAI_PERF_OVERLAY=0 \
xvfb-run -a scripts/play-anvil-cinematic.sh \
  --screenshot /tmp/aether-anvil-billboard-preview.ppm 180
```

The capture completed and the renderer shutdown reported no live owned VkImages.
Logs show preview meshes for cottonwood, sycamore and shrubs. The viewed PNG
(`/tmp/aether-anvil-billboard-preview.png`) confirms textured tree silhouettes in
Anvil, but also conspicuous close-up flat/dark intersecting planes. The capture
contains a location-discovery overlay. This demonstrates actual rendering, not
acceptable final near-field quality or behavioral equivalence.

Cache policy is snapshotted in world tables; preview caches have an explicit
versioned suffix and cannot be reused by the default path. Tests use synthetic
fixtures; local screenshots and game data are not committed.

No stable-60-fps or original billboard pivot/atlas/seed selection claim is made.
Broad species coverage, cell-boundary visual verification and faithful procedural
near trees remain open. The preview adds no per-frame geometry generation and
uses four triangles per definition, but that fact alone is not a performance test.

A second capture at (-192300,650,34000), yaw -132, pitch 2, after 360 warmup
frames also completed and was visually inspected:
`/tmp/aether-anvil-billboard-distance.png`. It shows the complete cottonwood
silhouette, including the trunk down to its placed base. Intersecting-plane
artifacts remain visible from this distance too; scene quality is not accepted
as faithful. Both runtime logs contain no VUID/Validation Error messages or
missing-preview-texture diagnostics. The final importer run, including missing
texture rejection, passed in 0.04 seconds.

## Follow-up: near trees incorrectly selected distant billboards

The prior preview-disabled capture did **not** prove near mesh selection. The
renderer reused static culling bounds to size vegetation LODs. Those bounds are
intentionally invalid for wind-marked vertices. Consequently a normal generated
tree could receive height zero and select its distant crossed billboard even
when it occupied hundreds of pixels.

LOD sizing now obtains finite rest-pose bounds for those vegetation draws and
aggregates the whole placed-tree group. Static culling still excludes deformed
geometry; rest-pose bounds are never used to reject it. Bounds are computed once
at upload, with no new per-frame geometry work, shader or serialized/cache change.

Executed verification (2026-11-28):
- Optimized runtime, policy tests and Vulkan smoke built.
- Renderer policy regression passed; wind geometry has invalid static culling
  bounds but a valid 1,200-unit LOD extent. Nonfinite geometry remains rejected.
- Focused ASan/UBSan with leak detection passed for the production bounds helper,
  including invalid indices.
- Vulkan smoke passed in 19.30 s. The added wind-marked near-only fixture (no far
  fallback) rendered 9,355 colored pixels. The original preview fixture rendered
  5,768. No VUID/Validation Error messages appeared.
- Same-camera, preview-disabled Anvil capture completed at
  `/tmp/aether-tree-lod-fixed.png`, position (-192300,650,34000), yaw -132, pitch 2.
  Visual inspection confirms a volumetric trunk/leaf-cluster silhouette replacing
  the full-tree crossed planes. The screenshot still has a location overlay.

The source audit confirms the current approximate near mesh has 20 trunk triangles
and 384 leaf triangles; each distant billboard has 4 triangles. Selecting that
near mesh correctly does not establish faithful reconstruction: branch topology,
crown shape and leaf distribution remain approximations. No stable-frame-rate
claim or complete SpeedTree support is made.

## Follow-up: overly bright leaf lighting

The near foliage shader previously supplied a 0.42 constant sunlight fill plus
front/back terms, while skipping directional shadow lookup when N.L was zero.
Back-facing leaves could therefore receive strong unshadowed sun even inside the
crown. This became apparent once the real near-LOD path was selected.

All thin-foliage direct illumination now requests shadow visibility, including
back transmission and grazing light. A shared CPU/Slang policy replaces the large
floor with bounded front scattering (0.65), weaker back transmission (0.25) and
a small grazing term (0.08). Ambient/GI continues to supply indirect illumination;
AO applies to that ambient contribution instead of attenuating leaf transmission
as though it were ambient fill. This is a modern shading approximation, not a
claim about decoded SpeedTree material behavior. The shared foliage path also
serves marked Skyrim foliage and grass; those scenes need broader visual review.

The shader variants and optimized runtime built. CPU policy regression and focused
ASan/UBSan with leak detection passed. Same-camera capture
`/tmp/aether-leaf-lighting-fixed.png` was rendered and visually inspected against
`/tmp/aether-tree-lod-fixed.png`: reduced yellow glow and darker crown interiors
with warm sunlit tips. Cinematic grading/exposure configuration, water, geometry
and LOD thresholds were unchanged. The capture still contains the discovery HUD.
No new textures or source assets were committed. FPS was not benchmarked; this
fix adds shadow queries for previously skipped back-facing foliage pixels.
Vulkan smoke passed in 21.73 seconds with no VUID/Validation Error log markers.
This checks the existing rendering suite; the new shadow-decision regression
executes the same shared policy used by Slang on the CPU.

## Normal maps and height relief — 2026-11-28

Generated SPT wood/leaf meshes now try an existing diffuse-basename `_n.dds`
companion using content provider precedence. Missing companions retain geometric
normals. Billboard normals are excluded. Streamed cell cache version 121 prevents
old cooked tree materials from hiding the change. The synthetic bark test checks
that a normal binding survives packing and uses BC1Linear rather than sRGB.

GPU materials now explicitly carry a resident height binding. The CPU and Slang
record stride is 176 bytes, with descriptor allocation still derived from sizeof.
Only static Skyrim Heightmap type 3 enables relief; normal alpha is not height.
The original UV derivatives still define the normal-map tangent frame, while
height traversal uses explicit gradients. See COMPATIBILITY.md for exclusions.

Validation: `odai`, regular and RT shader variants built. The Bethesda importer
and PBR material CTests passed. Vulkan smoke passed in 22.37 seconds: the synthetic
white-height surface had zero changed comparison pixels, and black-height relief
shifted 840 pixels. No validation error/VUID was reported. RT execution was not
tested. A 2133x1200 Anvil capture at the existing tree camera retained TAA and the
cinematic configuration; the discovery overlay is visible. This capture verifies
scene rendering, not Skyrim relief or sustained 60 fps. No proprietary capture
or assets are committed.

ASan/UBSan passed for the PBR material test (including the inline GPU material
conversion) and for the Bethesda importer test with cell_builder.cc instrumented.
Other linked legacy libraries used the normal build, so this is targeted CPU
coverage rather than a fully sanitized engine. The test navigation map was stale;
exact owning CTest targets were run directly.

## Crown coverage and foliage collision — 2026-11-28

The approximate SPT near crown previously used 64 independent random cluster
centers and only mostly upright cards. This allowed empty upper sectors and
edge-on gaps from below. Centers now occupy stratified height/azimuth bands with
seeded variation. Each cluster reorients one of its three existing cards toward
horizontal. The 384 leaf triangles, source textures, placed identity and load
order stay unchanged. This is an approximation repair, not recovered SPT topology
or verified original per-species leaf placement/atlas interpretation.

The capture exposed a separate collision error: generated cutout foliage and
whole-tree LOD cards entered the visible-triangle collision fallback. Horizontal
cards then became walkable roofs and pushed the forest camera into the canopy.
SPT fallback collision now admits only the generated trunk; leaf and billboard
cards are visual only. Source-reference provenance remains on trunk triangles.
Cell cache version 123 invalidates earlier cached geometry/collision.

Regression evidence: 32 synthetic seeds (broadleaf/conifer) check upper crown
quadrants, overhead card coverage and unchanged triangle counts. Cell assembly
checks exactly the trunk collision and no billboard-preview collision, preserving
reference FormID. Bethesda importer and rendering-policy CTests passed. A targeted
ASan/UBSan run of the generator passed across 256 seeds; importer regressions also
passed with spt_scene.cc and cell_builder.cc instrumented (other linked legacy
libraries are not fully sanitized). Vulkan smoke passed in 19.14 seconds and the installed-data monastery
capture was visually inspected. The final image retains natural canopy openings; original
SpeedTree geometry fidelity remains unsupported. No sustained 60 fps measurement
was made, and changed card orientation can change overdraw despite equal triangles.

## Fuller decoded-preview crowns

The opt-in decoded SPT preview now budgets up to 512 leaf clusters per tree
(previously 384), with a higher bounded path-coverage request derived from the
same decoded leaf frequency. Leaf-map dimensions, branch attachment windows,
branch topology, source offsets and the zero-frequency leafless case remain
intact. The scene converter raises the minimum spray scale from 0.90 to 1.0,
retaining its seeded size variation so neighboring sprays overlap more naturally.
The near mesh has at most 3,072 leaf triangles; medium/far billboards are unchanged.
This is visual reconstruction policy, not verified original SpeedTree semantics.
Cell build version 124 invalidates previously cooked sparse crowns.

Verification: the preview and Bethesda importer CTests passed (2/2). The preview
suite exercises 32 seeds, finite bounds/indices, deterministic leaf placement and
source offsets, malformed input and zero leaf frequency. A separately compiled
ASan/UBSan executable instrumenting both generator sources and the SPT wire/spline
readers passed with leak detection enabled. This is CPU generator coverage, not a
fully sanitized renderer.

The optimized runtime built successfully and the priory god-ray capture was
visually inspected. At unchanged 0.70 render scale, frames 180–359 measured
20.5326 ms median frame interval (~49 FPS), 24.0374 ms p95; median GPU time
20.0973 ms, 22.9939 ms p95. The previous sparse-crown capture measured ~56 FPS.
These separate stationary captures indicate a material foliage cost, not a
controlled isolated pass benchmark. The fuller crowns remain below the 60 FPS
target; no quality reduction elsewhere was used to conceal that cost.

## Thin-leaf lighting correction

The foliage material path now averages sky irradiance from both sides of the
shading normal, so viewing the reverse of a leaf card does not select a different
ambient hemisphere. Its screen-space ambient occlusion retains 35% of the solid
surface attenuation, accounting approximately for porous cutout sprays. This
changes only indirect occlusion; sun shadow queries and their visibility remain
intact. Back transmission increases from 0.25 to 0.45, still below 0.65 front
reflection. These are explicit artistic thin-leaf approximations, not decoded
SpeedTree material parameters. Solid materials, source meshes and normal maps
are unchanged. The shared foliage path also applies to other games' materials
that already opt into this policy; only the Oblivion showcase was visually checked.

Both regular and RT shader variants compiled. The rendering-policy CTest passed,
including opaque AO preservation, bounded porous AO, and shadow-query regressions.
The same CPU policy suite passed ASan/UBSan with leak detection. The RT variant
was compiled but not executed; shader compilation and CPU tests alone do not
establish GPU correctness.

The priory god-ray capture was rendered and inspected at unchanged 0.70 scale.
Leaves retain visible green detail in shade and stronger backlighting, while
canopy shadows remain. Frames 180–359 measured 21.1022 ms median (~47 FPS),
23.9948 ms p95; GPU median 20.68305 ms, p95 23.7334 ms. The preceding fuller-crown
capture was ~49 FPS; these separate runs are not an isolated performance test.
The 60 FPS target remains unmet. Vulkan validation was off for this capture.
