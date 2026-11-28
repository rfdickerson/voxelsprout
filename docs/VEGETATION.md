# Oblivion vegetation: research and first decoding slice

This work follows the requested seven-phase vegetation plan. Phase 1 records
current evidence and unresolved questions. Phase 2 begins with independently
testable wire decoding and inspection. Phase 3 now has an explicit billboard preview described below; Phases 4–7
remain unfinished. The default live tree presentation remains unchanged.

## Responsibilities

- `formats/spt`: bounded wire reading; no filesystem, Vulkan or tree generation.
- `formats/esm`: Oblivion TREE and REFR wire fields; no seed-selection policy.
- `content`: existing master mapping, identity, revision chains and winning REFR
  links. Owned source bytes retain unknown fields and exact source offsets.
- Existing `FalloutAssetSource`: loose/BSA resolution, provider priority and
  fingerprints for the corpus tool. Archive extraction is not duplicated.
- Future game interpretation belongs in `games/oblivion`; compiled neutral meshes
  and materials belong at the assets/scene boundary. Runtime placement and the
  renderer must consume neutral data, never SPT or plugin records.

The preserved engine's `spt_scene.cc` currently scans strings and builds
approximate trunk/leaf geometry with billboard fallback. It is not a faithful
SpeedTree implementation. Its older TREE path retains one seed and treats CNAM
as eight floats. The new headless decoder does not make that runtime path faithful;
replacing it requires a later, separately validated scene integration change.

## Verified record layouts and limits

[xEdit's TES4 definitions](https://raw.githubusercontent.com/TES5Edit/TES5Edit/dev-4.1.6/Core/wbDefinitionsTES4.pas)
provide the field interpretation reference. Local plugin observations corroborate
sizes and seed multiplicity, not every behavioral meaning.

| Field | Preserved interpretation |
|---|---|
| TREE MODL / ICON | Model path / leaf texture path, original spelling |
| SNAM | Array of u32 seeds, including empty versus absent |
| CNAM | Five floats: curvature, minimum/maximum leaf angle, branch/leaf dimming; signed i32 shadow radius; two floats: rock/rustle speed |
| BNAM | Two floats: billboard width and height |
| REFR NAME | Base FormID resolved in the originating plugin's master namespace |
| REFR DATA / XSCL | Source position and rotation triples / optional scale |

Paths are bounded ASCII NUL-terminated strings; unsupported encodings and malformed
sizes are errors. Repeated known fields are rejected. Numeric fields must be finite;
billboard dimensions and explicit instance scales must be positive in this slice.
Missing fields remain absent; no generator, seed or transform defaults are invented.
Rotation is retained in source radians with no engine-axis conversion.
Unknown TREE subrecords retain their indexed ranges and source bytes.

TREE definitions use the existing stable `(origin plugin, object ID)` identity.
Overrides retain all prior revisions. Deletions suppress the winning definition;
a later override may revive it. Reference auditing uses the winning definition,
while provenance still identifies each original source. The existing headless
plugin restrictions (including compressed records and total byte budget) still
apply; this does not enable complete retail plugin ingestion in Aether.

Local `Oblivion.esm` inspection found 142 TREE, 108 GRAS, 229 LTEX and 31,823 LAND
records. All TREE CNAM fields were 32 bytes and BNAM fields 8 bytes. SNAM occurred
in 140 records: 83 with one seed, 49 with five, 3 with six, 4 with four, and 1 with
seven. This proves the single-seed representation loses data. It does not prove
how the game selects a variant for a reference.

## Research gaps and next evidence needed

| Area | Current evidence / remaining question |
|---|---|
| SPT versions and branch splines | Initial and level-block wire layouts observed; full hierarchy, interpolation and exact SDK revision unresolved. [SPT subset](formats/spt.md) stops at unknown tags. |
| Bark | Cottonwood authoring TGA path and installed DDS observed; lookup precedence must use VFS. Other species need texture-resolution audits. |
| Leaves / fronds | Leaf path retained. Atlas tile selection, UVs, card orientation, frond geometry and parameter semantics remain unverified. |
| Billboards / distant LOD | BNAM dimensions retained; existing fallback is approximate. Original atlas selection, pivot, seed correspondence and distant placement datasets require separate verification. |
| Seeds | Complete authored arrays retained. Instance selection and deterministic generator behavior remain unresolved. |
| Collision | SPT collision sections are opaque; do not substitute a cylinder as compatibility collision. |
| Transforms | Original REFR values retained and load-order links tested. End-to-end axis, pivot and grounding verification is deferred to Phase 3. |
| GRAS / LTEX / LAND | Existing importer reads LTEX GNAM grass links and LAND BTXT/ATXT/VTXT material layers; GRAS contains density, slope, water and variation controls. Exact original sampling, density calibration, exclusion and boundary behavior are not verified. |

The existing `skyrim_grass.cc` scatter path is shared through cell building;
its presence is not evidence of Oblivion placement equivalence. Future work must
preserve terrain material weights, exclusions and record-specific constraints,
then test deterministic world-space sampling across cell reloads and boundaries.
Placed FLOR and other world objects remain separate from grass scattering.

## Tools

```sh
build-aether-debug/aether inspect spt --profile oblivion /path/to/user-owned.spt
build-linux-relwithdebinfo/odai_spt_inspector /path/to/profile.json /tmp/spt-report.json
```

The single-file CLI writes JSON. The corpus tool enumerates unique winning VFS
paths and records provider, archive, priority, content fingerprint, parsed fields,
first unsupported offset/tag and aggregate timings. It reuses the profile resolver
and BSA decompressor. A tool-only target bridge is explained in
[ADR 0009](decisions/0009-vegetation-inspection.md).

Exit 0 means the requested wire inspection reached EOF without warnings; it never
means tree generation is supported. Exit 4 identifies unsupported tails, malformed
input or coverage warnings; exit 3 identifies I/O/profile failures. The corpus
limit is 10,000 assets / 256 MiB inspected data, with 16 MiB per parser input.
VFS extraction happens before the parser budget check and retains the existing
VFS allocation policy. Do not treat this tool as an archive sandbox.
Reports contain local paths and asset metadata; review them before sharing.

Only legally obtained local data was inspected. No proprietary bytes, textures,
SDK or third-party implementation were added. Tests use synthetic byte fixtures.
See [verification](validation/VEGETATION-DECODING.md) for executed checks.


The second Phase 2 increment reads tag 1014 and level-block envelopes/scalars
through 6017, preserving spline payloads as explicitly uninterpreted bytes.
All 113 corpus assets now stop at tag 3000. Count/block agreement is observed,
not a general validation guarantee. See [the field contract](formats/spt.md).

## Initial rendering slice: explicit billboard preview

An opt-in legacy runtime preview now uses the installed per-species billboard
texture and TREE BNAM dimensions at the existing resolved REFR transform/scale:

```sh
ODAI_OBLIVION_TREE_BILLBOARDS=1 scripts/play-anvil-cinematic.sh
```

The flag is snapshotted into world tables before streaming. The streamer uses a
separate `_tree-billboard-preview-v1` cache namespace, so disabling it restores
the ordinary path without reusing preview geometry. The default remains unchanged.
This is a partial Phase 3 presentation check, not completion of procedural SPT
support or original-game visual equivalence.

The preview reuses VFS texture resolution, decoded-texture caching, cell assembly,
reference provenance, shared per-definition meshes and the existing packed Vulkan
path. One mesh has eight vertices and four triangles at every distance; there
are no per-frame geometry builds or new descriptors/pipelines. Renderer code
receives neutral geometry/material flags, not TREE or SPT data.

The model stem selects `trees/billboards/<stem>.dds`, as in the existing retail
billboard path. Missing/unsupported textures and absent, nonpositive or nonfinite
dimensions are diagnosed; no invented bounds, leaf-only substitute or untextured
preview is emitted. Reference identity, source model path, translation, rotation
and scale remain on the existing instance. Original seed arrays remain in content
metadata; this preview does not select or generate a seed variant.

The presentation convention is two stationary crossed, alpha-tested, two-sided
cards using the whole texture, centred horizontally with the base at source Z=0.
No generated trunk, branch topology, wind or collision is added. Crossed cards,
base pivot and full-image UV placement are explicit preview conventions, not
verified reproduction of the original billboard orientation/atlas/pivot rules.
The geometry carries the existing baked-tree lighting flag. Close-up intersecting
planes remain visibly flat/dark; this is unsuitable as the final near-tree path.

Synthetic CPU and Vulkan pixel tests, sanitizer checks and installed-data capture
results are recorded in [rendering verification](validation/VEGETATION-RENDERING.md).

Near-LOD selection follow-up: wind-deformed geometry now uses rest-pose extents
for LOD sizing independently of conservative culling. The previous shared bound
could be invalid and collapse the projected height to zero, selecting billboards
nearby. Same-camera visual and GPU regression evidence is recorded in the
[rendering verification](validation/VEGETATION-RENDERING.md). The selected near
mesh is still the existing approximate trunk and leaf clusters, not reconstructed
original SpeedTree geometry.


The current parity workstream is tracked in [SPEEDTREE-PARITY](SPEEDTREE-PARITY.md).
The latest parser increment reaches 11000 across all 113 local assets, retaining
leaf/material/LOD wire data; full decoding and original geometry generation are
still unsupported. Better live approximate crowns do not satisfy parity gates.


The current wire reader reaches EOF in all 113 local trees with zero malformed
fields or unknown tails. Surface/flare/composite values retain exact spans and
provenance; splines and the ambiguous four-byte shadow word remain explicitly
uninterpreted. EOF is not semantic validity or generation support. Later-section hierarchy,
runtime collision, wind, frond generation and full SpeedTree parity remain
unsupported; the live approximation is unchanged. See [SPT evidence](formats/spt.md).


Initial tree structure now has a separate bounded validator through the first
1001 marker. All 113 local assets pass, with ordered level/leaf-map blocks,
matching counts and source ranges. JSON exposes this limited scope separately
from wire coverage. Spline semantics and faithful generation remain unsupported.


Spline follow-up: the separate decoder now interprets control-point grammar
(position, tangent, weight) in all 4037 local spline payloads. Raw bytes and
source provenance remain unchanged; header roles, curve evaluation and generator
semantics are still unsupported. JSON reports evaluation_supported:false.
See [the supported spline subset](formats/spt.md#verified-spline-control-point-interpretation).


An opt-in decoded mesh experiment is now available via
scripts/render-spt-mesh-preview.sh (ODAI_SPT_MESH_PREVIEW=1). It generates bounded
branches using decoded level header values/windows and places approximate leaf
clusters at their tips. This does not evaluate original splines or reproduce
SpeedTree topology/RNG/LOD. Default rendering is unchanged; experiment caches and
collision behavior are isolated. See [ADR 0010](decisions/0010-experimental-spt-mesh-preview.md).


The opt-in v5 mesh preview now uses segmented curved branches, control-polygon
radius taper, balanced parent branching and denser path-distributed foliage sized
from decoded leaf maps. Original Bezier/SpeedTree evaluation is still unsupported.
The v5 cache separates this geometry from earlier experiments and default scenes.

The v9 visual experiment additionally samples angle/gravity profiles and weights
leaf coverage by branch path length within decoded placement windows. Decoded
last-level length profiles bound the leaf spread. This is opt-in approximation,
not verified curve evaluation or SpeedTree generation. Source provenance and
geometry caps remain unchanged; tests/sanitizers were skipped for this visual
iteration at the user's request. See ADR 0010 and the vegetation validation log.

The v11 visual iteration separates the three cards in each cluster into a
parent-tangent-aligned leaf spray using the decoded leaf-length envelope. Branch
allocation now reserves capacity for every remaining woody level, including the
five-level oak seen at Weynon. The maximum remains 64 branches and 384 three-card
clusters. Source level/map offsets are retained; original atlas/leaf placement
is still unverified. Build and captures only; tests/sanitizers were skipped on
request for this visual iteration.
