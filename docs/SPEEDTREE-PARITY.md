# Oblivion SpeedTree parity contract

Requested 2026-11-28. **Not achieved.** The current live near-tree mesh is a
presentation approximation: a tapered cylinder, seeded leaf cards and retail
billboard textures. Better coverage or lighting does not make it SpeedTree parity.
No further aesthetic substitution counts as completion of this workstream.

## Reference and acceptance gates

The target is original Oblivion (2006), with recorded executable revision, plugin
load order, winning SPT/texture fingerprints, TREE definition and placed REFR.
The SPT signature alone does not identify the generator revision. A modern
SpeedTree SDK reading `.stsdk` is not evidence that it reproduces this generator.

| Gate | Required evidence | Current state |
| --- | --- | --- |
| Wire data | Bounded complete decoding, exact field spans, unsupported sections explicit | All 113 local streams reach EOF; initial tree section validated separately; spline control points decoded; evaluation, opaque shadow and later hierarchy unresolved |
| Tree interpretation | Full SNAM array, CNAM roles, seed selection and effective override provenance | Headless arrays retained; live single-seed selection unverified |
| Branches | Original seed/RNG sequence, recursive topology, spline evaluation, radii, normals and bark UVs | Unsupported; live cylinder is not authored branching |
| Leaves/fronds | Authored sizes, origins, atlas quads, orientations, placement and frond topology | Leaf/material/LOD wire values retained; generator semantics unverified |
| LOD | Original near/reduced geometry, billboard views/pivots and transition behavior | Approximate live selection and crossed billboards |
| Wind | Branch weights and leaf rocking/rustling measured at controlled time/wind | Approximate shader animation |
| Collision | Decoded original primitives with placed transform/provenance | Sphere/capsule wire values retained; runtime transforms/semantics unsupported; trunk fallback is not compatibility collision |
| Rendering | Matched camera/light/exposure, reference silhouettes and material response | Existing synthetic GPU tests are not original-game parity tests |
| Performance | Representative near/mid/far forest runs with streaming and frame-time percentiles | No parity performance acceptance yet |

Geometry acceptance must compare branch connectivity, vertex/index counts or
canonicalized topology, bounding boxes, UV seams, leaf-card transforms and alpha
coverage for the same source and seed. Compare silhouettes from multiple azimuths
and above/below, not one screenshot. Numerical tolerances must be justified from
reference capture precision; do not choose them merely to pass current output.
Use wind-off and fixed-time wind-on cases, isolated trees and placed references,
all installed species, multiple seed-array entries and LOD boundary sweeps.

## Reference acquisition and implementation boundary

Two viable evidence routes remain to be established: a legally usable matching
legacy SDK/export workflow, or captures from the installed original game and
independent reconstruction. SDK availability was asked of the user; none was
provided or linked during this increment. The local game executable and Proton
are installed, but no renderdoccmd, apitrace or standalone wine command was found
on PATH. That is an environment observation, not proof that capture is impossible.

Do not copy unofficial SDK source, assume public availability grants a license,
or make a proprietary SDK a mandatory runtime dependency. Review actual supplied
terms before choosing an SDK integration/export route. No such licensing decision
is made here. Independently implemented format facts are distinct from copying
an implementation or reproducing its procedural algorithm.

Keep decoding in `aether_formats`, game-specific interpretation in the eventual
concrete Oblivion game target, compilation/provenance at the assets boundary, and
renderer-facing meshes in scene. The current headless inspector bridge remains
tool-only. Any runtime replacement needs a separate tested integration decision;
do not wire the partial parser into the renderer or silently call approximations
compatible. Cache keys must eventually include source/texture winners, effective
TREE data, selected seed and compiler version/settings.

## This increment

The bounded parser now preserves leaf records, fixed material vectors and LOD
parameters beyond the previous tag-3000 boundary. Documented counted atlas arrays
also have bounded decoding and synthetic tests; they have **not** been encountered
before the local corpus's next boundary. The original data/provenance is unchanged.
No live tree geometry, seed-selection rule or visual parity claim is introduced.
See [wire evidence](formats/spt.md) and [executed checks](validation/VEGETATION-DECODING.md).

The local corpus now reaches EOF, including surface/flare/composite fields and
an explicitly opaque shadow word; no runtime behavior changed. Next evidence:
verify later-section hierarchy and spline grammar; obtain original computed-mesh
references before implementing recursive generation or changing leaf atlas policy.


Initial-tree validation now checks ordered fields and level/leaf-map counts,
returning exact source ranges for all 113 local trees. This is a bounded
structural gate through the first 1001 marker; no procedural topology, spline
evaluation or renderer integration is implied.


Spline control-point grammar now decodes for all 4037 local payloads, preserving
8673 points and per-number source spans. This satisfies bounded grammar/parameter
extraction only. Evaluation, tangent-weight scaling, header roles, variance/RNG
and procedural branching still require reference evidence before implementation.


An opt-in decoded mesh experiment is now available via
scripts/render-spt-mesh-preview.sh (ODAI_SPT_MESH_PREVIEW=1). It generates bounded
branches using decoded level header values/windows and places approximate leaf
clusters at their tips. This does not evaluate original splines or reproduce
SpeedTree topology/RNG/LOD. Default rendering is unchanged; experiment caches and
collision behavior are isolated. See [ADR 0010](decisions/0010-experimental-spt-mesh-preview.md).
