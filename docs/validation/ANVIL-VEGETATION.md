# Harbor vegetation inspection — 2026-11-28

## Confirmed failures and fixes

The harbor cottonwood is TREE 0x1e563 (TreeCottonwoodSU), including placed
reference 0xba259 in Tamriel (-48,-8), engine position
(-193808,170.335,32323.3). Its retail SPT contains an authoring path ending in
TreeCottonwoodBark.tga, while the game archive ships
textures/trees/branches/treecottonwoodbark.dds. The scanner previously recognized
only .dds strings, so it emitted near leaves without wood. Local asset audit
confirmed three parts before the fix: near leaves, medium billboard, far
billboard; no bark dependency. After .tga-to-DDS stem resolution, the audit
confirms four parts and a resolved, parsed bark texture.

Source observations were made with the project's BSA extractor against the
user-provided Oblivion - Meshes.bsa and texture archive. No external
implementation or proprietary asset bytes were added. Synthetic fixtures use
invented paths and include uppercase TGA, exporter directories and a normal-map
candidate preceding albedo. Wood stays opaque; leaves remain two-sided cutouts.
An unidentified bark path now selects the complete retail near billboard rather
than emitting leaves alone. This fallback still depends on a resolvable billboard.

The renderer independently measured each part for projected-size LOD selection.
A short trunk, elevated crown and full-height billboard therefore disagreed on
which LOD to draw. Upload now aggregates one envelope per contiguous placed-tree
group and supplies the same centre/height to all its parts. Actual per-shape
bounds remain available for frustum culling. Group work happens at upload, not
every frame; group IDs cannot join unrelated later runs. No packed/cooked file
layout changes were made. Cell build cache version is 120 so cached leaf-only
geometry is rebuilt.

Leaf/billboard card normals also disagreed with the emitted triangle winding.
They now use right-cross-up, including tilted cards. Synthetic tests check
normal/winding agreement, complete fallback, opaque wood, and shared tree LOD
envelopes with distinct groups and invalid parts.

The fresh-cache review also found unmarked SPT billboard parts: they bypassed
the existing orientation-independent atlas lighting and appeared as differently
lit walls. They now carry the TreeLod material marker; generated leaf cards use
the existing two-sided foliage wrap/transmission path. A synthetic SPT/texture
cell assembly regression checks that opaque wood and billboard lighting reach
packed renderer vertices.

## Scope and remaining limitations

Oblivion SPT support is still approximate: the scanner checks the header and
inventories strings, not the complete tagged procedural grammar. Near geometry
is a generated tapered cylinder plus seeded leaf cards, not the original
SpeedTree branch topology, crown layout, wind simulation or collision.
Medium/far geometry uses retail billboard cards, with visible card artifacts and
abrupt detail transitions possible. These fixes restore missing wood and
consistent selection; they do not establish complete original-game fidelity.

Skyrim TREE NIFs follow the separate NIF geometry path and retain independent
wood/leaf material flags. Grass placement retains its cutout/two-sided handling.
No unrelated grass, NIF, lighting, water, reflection or temporal settings were
changed. Real-data visual verification here covers the harbor cottonwood, not
every species or all three games.

## Verification

Optimized runtime/importer builds and three focused CTest suites passed
(imported scene, Bethesda import, imported render policy). Focused ASan/UBSan
with leak detection passed for SPT texture conversion/model generation and the
renderer LOD bounds helper. Final Vulkan smoke passed in 21.70 seconds with zero
validation errors after the upload, normal and material corrections. The harbor asset audit resolves bark, leaves and billboard textures.
The real-data capture shows a visible trunk; approximate card appearance remains.

Local evidence: captures/anvil-cinematic/harbor-tree-fixed.png.
Reproduce the source audit with the existing scene-asset-audit profile and
Tamriel cell (-48,-8). Capture camera: position (-193100,450,33000),
yaw -136.3, pitch 9, cinematic Anvil profile.
