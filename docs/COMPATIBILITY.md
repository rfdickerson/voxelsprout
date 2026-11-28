# Aether compatibility matrix

This matrix describes the new Aether targets only. Existing legacy source and
`PARITY.md` are not evidence of Aether support. **No game is playable.** M1 inspects file envelopes only; it does not load
content into a runtime. Planned means unimplemented and unverified.

| Capability | Morrowind | Oblivion (2006) | Skyrim |
| --- | --- | --- | --- |
| Bounded integer/float byte primitives | Shared core tested | Shared core tested | Shared core tested |
| Automatic game/patch detection | Unsupported; explicit profile required | Unsupported; explicit profile required | Unsupported; explicit profile required |
| Versioned BSA header/index extents | Implemented: 0x100 | Implemented: 103 | Implemented: classic 104 |
| Plugin framing and HEDR | Implemented: 1.2/1.3 | Implemented: 0.8/1.0 | Implemented: 0.94/1.70 |
| Full archive validation/extraction | Unsupported | Unsupported | Unsupported |
| Record semantics / content loading | Unsupported | Unsupported | Unsupported |
| Master graph/order validation and provenance | Implemented, synthetic | Implemented, synthetic | Implemented, synthetic |
| Identities, override history and tombstones | Partial: typed STAT/SPEL/NPC_/SCPT/RACE/CLAS/FACT/BODY | Full-plugin identities; opaque semantics | Full-plugin identities; opaque semantics |
| Reference audit | Partial: NPC_/RACE spells; NPC_ script/race/class/faction/head/hair; FACT reactions; BODY race | Partial: REFR.NAME | Partial: REFR.NAME |
| Standalone DDS to neutral image | Partial: legacy 2D subset | Partial: same DDS subset | Partial: same DDS subset |
| NIF mesh conversion | Partial: 4.0.0.2 root NiTriShape subset | Unsupported | Unsupported |
| Material conversion | Unsupported | Unsupported | Unsupported |
| Runtime game mechanics | Unsupported | Unsupported | Unsupported |
| Scripts, dialogue and quests | Unsupported | Unsupported | Unsupported |
| Vulkan rendering | Unsupported | Unsupported | Unsupported |
| Original saves / script-extender binaries | Not committed | Not committed | Not committed |

Verification: the core, inspection and content suites use synthetic bytes only; these are
not retail-game compliance tests. [M1 validation](validation/AETHER-M1.md) records
Debug, Release, ASan/UBSan and headless library builds. The exact accepted subset,
commands, diagnostics and limitations are in [INSPECTION](INSPECTION.md).
[M2 validation](validation/AETHER-M2.md) records the resolution checks;
[CONTENT](CONTENT.md) defines supported identities, fields, ordering and limits.

Archive inspection validates header/index extents only, not entries, names,
hashes or asset payloads. Plugin inspection validates uncompressed framing and
HEDR only; the separate M2 metadata decoder interprets the fields listed in CONTENT. Compressed plugin records, XXXX lengths,
TES3 saves, unsupported versions and post-classic Skyrim forms are rejected. The
CLI caps regular-file input at 256 MiB. No extraction or decompression is provided.

Linux CPU execution is locally verified. Windows has CI definitions but still
requires a successful remote run before a verified-platform claim. No GPU API,
retail game files, or original-engine behavior was exercised for M1.

## Selected inspection profiles

- Morrowind: PC GOTY 1.6.1820 with Tribunal/Bloodmoon as the future retail baseline.
- Oblivion: original PC 1.2.0416 with Shivering Isles; other DLC remains unaccepted.
- Skyrim: original 2011 PC line at 1.9.32.0.8 with Dawnguard/Hearthfire/Dragonborn
  as the future retail baseline. SE/AE/VR and Remastered are not selected profiles.

These selections settle the intended scope for later evidence collection. Header
versions cannot establish executable patch or expansion provenance. No expansion
or patch compatibility is implied by successful envelope inspection.

Preserve record identity, provenance and load order. Generation-specific readers
must not share interpretation merely because signatures match. Future format
inspectors may retain unknown payloads with diagnostics; runtime must fail on
unsupported required semantics instead of silently substituting script behavior,
records or materials. Modern gameplay changes must remain opt-in and distinct
from compatibility mode. The CLI supports inspection and bounded resolution; no game runtime is provided.

Every supported entry must name a tested game version, accepted feature subset,
verification command and remaining limitations. Optional local probes use
legally obtained data and publish observations rather than proprietary fixtures.


M2 resolution preserves caller order, source bytes/labels, file-local master
order and every revision. Missing masters, cycles, duplicates, misordering and
unsupported identities fail explicitly. Selected missing/deleted/null references
produce diagnostics and CLI exit 4. A successful reference audit does not validate
opaque fields or all references. TES3 special identities and non-ASCII names,
injected/light/dynamic IDs, ignored records, Skyrim partial CELL/DIAL/WRLD forms,
compressed records and XXXX remain unsupported. No real game files were tested.


M3 texture coverage is a shared container subset, not material compatibility:
RGBA/BGRA and DXT1/3/5 mip payloads only, explicit linear/sRGB interpretation.
DX10, cube/volume/array textures and other layouts fail explicitly. The [minimal NIF subset](formats/nif.md) now converts Morrowind root-shape geometry. No
material fallback, resolved asset lookup or GPU upload exists. See
[ASSETS](ASSETS.md) and [M3 verification](validation/AETHER-M3.md).

## Oblivion vegetation inspection

**Partial, headless only:** bounded SPT initial fields, explicit unsupported tails,
TREE model/leaf paths, full seed arrays, CNAM/BNAM and REFR transforms are retained.
Existing full-plugin identity, provenance and load order apply. Synthetic tests
cover overrides/deletion/revival. Retail corpus: 113 prefixes through level-block fields readable,
113 unsupported tails at tag 3000; no faithful tree-generation claim. The live legacy tree
approximation remains separate. See [VEGETATION](VEGETATION.md).

SPT 1014 and level-block envelopes/scalars are inspectable; spline payloads are
preserved as opaque bytes. Hierarchy consistency and spline evaluation are not
validated. Source offsets, provider provenance and fingerprints remain intact.


An opt-in Oblivion billboard preview now draws original texture files with TREE
bounds and existing reference transforms. It is a partial Phase 3 rendering
slice; crossed-card/pivot conventions, seed variants and near-tree fidelity are
not verified. Missing metadata/textures are explicit failures. Normal runtime
presentation is unchanged. See [VEGETATION](VEGETATION.md).

### Legacy renderer normal maps and surface relief

The legacy playable renderer uses tangent-space normal maps for supported static
NIF materials, layered terrain normals and water normals. Generated Oblivion SPT
branch/leaf meshes now resolve existing `_n.dds` companions through the same
content provider precedence as diffuse textures, sampling vectors linearly.
Whole-tree billboards do not acquire companion normals. This does not extend
Aether's headless NIF conversion subset or make procedural SPT reconstruction exact.

Skyrim `BSLightingShaderProperty` Heightmap (type 3) now carries its separate
texture-set slot 3 through GPU residency into bounded parallax relief. The
renderer uses 12 steps, linear hit interpolation, a conservative 0.025 UV-depth
scale and grazing-angle fade. Scale is a rendering approximation, not an inferred
original-game parameter. White is the undisplaced top surface, black is deepest.
Normal/gloss alpha is never interpreted as height. Missing/nonresident height
textures leave UVs unchanged. Original paths and source flags remain retained.

Relief excludes cutout/blended surfaces, terrain, skinned/model-space-normal and
animated materials. Types 7 and 11 (occlusion-specific and multilayer properties),
Morrowind/Oblivion height import, silhouette displacement, parallax self-shadowing,
depth displacement and collision displacement remain unsupported. Normal mapping
is not evidence that a height texture exists. No extra relief samples run for
materials without a valid height binding; no sustained 60 fps claim is made.

Legacy SPT near-canopy coverage uses stratified seeded clusters and one overhead
card per cluster at the existing triangle budget. This remains approximate geometry.
Generated leaves and whole-tree LOD cards are excluded from fallback collision;
only generated wood participates. No new SPT field layouts or original leaf-atlas
semantics are claimed. See validation/VEGETATION-RENDERING.md for regressions.

Oblivion SPT headless inspection now includes leaf/material/LOD wire fields and
bounded counted real arrays. All 113 audited assets still stop at unsupported
11000; geometry, original seed generation and faithful SpeedTree rendering remain
unsupported. [Parity contract](SPEEDTREE-PARITY.md).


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

The v11 opt-in vegetation preview separates leaf cards into decoded-profile
sprays and reserves branches for deeper woody levels; this changes no parity
status. The legacy Oblivion weather adapter now uses planar cloud sheets rather
than a Fallout-style fisheye projection. Locally inspected Clear-weather source
textures and two Weynon captures support that presentation correction; original
sky UVs and other/modded weathers remain unverified. See the vegetation validation
log for the visual-only evidence and explicitly skipped tests/sanitizers.


### Legacy Oblivion distant terrain

The playable legacy path now loads up to nine authored 32-cell terrain NIFs
around the camera, with matching baked diffuse DDS tiles. The near detailed LAND
square replaces fully covered LOD triangles; boundary triangles overlap with a
96-unit vertical sink. CPU decoding and packing run on the existing job pool;
render-thread publication retains the previous terrain until replacement.
Mesh paths, texture paths and the source worldspace ID remain attached to the
neutral scene. No Bethesda types are added to the renderer.

This is a bounded base-plugin-worldspace slice, verified locally in Tamriel near
Weynon. Remapped mod worldspaces, inherited worldspace terrain, generated `_fn`
normal textures, distant water and seamless terrain morphing are not supported
by the terrain increment. Distant trees/buildings now have the separate bounded
legacy slice described below. Missing tiles are sparse coverage;
malformed tiles and missing baked diffuse textures are diagnosed and skipped.
This legacy work does not advance the separate headless M3 compatibility gate.
See [distant terrain validation](validation/OBLIVION-DISTANT-TERRAIN.md).


### Legacy Oblivion distant trees and buildings

The preserved playable renderer now adds authored `_far.nif` buildings selected
by resolved TES4 STAT/REFR VWD policy and lightweight TREE billboards beyond
actual detailed-cell residency. Defaults are 16 cells for trees and 32 for
buildings, with background preparation and spatial draw batching. Original
reference identities, asset paths, overrides/deletions and initial enable-parent
states are retained. Near tree meshes are unchanged.

Only the available authored far assets are used; unflagged/missing building LOD
and other base types are unsupported. Tree card orientation/pivot and transitions
remain approximate; runtime script-driven remote enable changes and full SpeedTree
parity are not established. See [validation and sources](validation/OBLIVION-DISTANT-SCENERY.md).

The optional decoded SPT preview now permits up to 512 leaf clusters per near tree
and slightly fuller overlapping sprays. Decoded map sizes/source offsets and far
billboards remain intact; this does not change SpeedTree parity status. See the
[vegetation validation log](validation/VEGETATION-RENDERING.md) for regression and
sanitizer coverage.

Legacy foliage lighting uses two-sided sky irradiance, softened porous-surface
AO and shadowed back transmission. This remains an artistic material policy,
not verified original SpeedTree shading; see the vegetation validation log.
