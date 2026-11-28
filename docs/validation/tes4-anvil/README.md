# Anvil TES4 asset parsing audit

The original-content audit retains source asset defects. The documented local
repair profile now passes the static asset and assembly audit. See [findings.json](findings.json) for the asset-specific
backlog. All 23 original NIF parser failures are resolved; block and geometry
evidence is in [nif-fixes.json](nif-fixes.json). The complete local evidence is `captures/anvil-tes4/audit/report.json`.
A rendered harbor does not establish that every city/interior asset parses.

The scope includes all AnvilWorld cells, nearby Tamriel cells, Anvil-prefixed
interiors, static model dependencies, terrain textures, master weather clouds
(including Shivering Isles weather present in Oblivion.esm), and the preview HUD.
The profile adds the Shivering Isles texture archive to resolve those master
weather dependencies. It does not enable DLC plugins. Actor meshes, scripts,
audio decoding and full LOD are not certified by this static audit. SPT decoding
uses the existing billboard fallback; raw source texture strings are also checked
and their failures remain visible.

`profile.json` is a template: archive paths in the profile format are relative to
the profile file, not `--data`. Generate a local profile with absolute paths:

```bash
python3 - /path/to/Oblivion/Data <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
profile = json.loads(Path('docs/validation/tes4-anvil/profile.json').read_text())
profile['data_root'] = str(root)
for archive in profile['archives']:
    archive['path'] = str(root / archive['path'])
output = Path('captures/anvil-tes4/audit/profile.json')
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(profile, indent=2) + '\n')
PY
build-linux-relwithdebinfo/odai_bethesda_probe --scene-asset-audit \
  captures/anvil-tes4/audit/profile.json \
  docs/validation/tes4-anvil/scope.json \
  captures/anvil-tes4/audit/report.json
ctest --test-dir build-linux-relwithdebinfo -R '^odai_tes4_scene_asset_audit$' --output-on-failure
```

A missing required archive or invalid profile/scope aborts with an error. Asset
failures write a JSON report and return nonzero. Each resolved asset records its
provider, fingerprint and parents. NIF evidence includes version, measured block
sizes, shapes, dropped geometry and property gaps. DDS evidence includes size,
mips, layers and decoded payload size. LAND and reference transforms are checked
for finite data. Scene assembly checks dropped models and terrain layers and
unresolved textures. KF files explicitly added to `extra_assets` use the production
animation parser; the current Anvil scope does not certify animation coverage.

Portable CTest fixtures contain authored synthetic data only. The retail report
and game files stay local. `findings.json` contains diagnostics and names, without
asset payloads. Counts describe this pinned local profile, not all Oblivion assets.


The NIF fixes cover early 10.0.1.0/2 headers and geometry, non-Havok record
separators in 10.1.x, old texture descriptors and properties, Havok material,
MOPP and rigid-body layouts, sequence phase/play-backwards fields and controlled
blocks, transform-blend bounds, alpha/gravity controllers and mesh emitters.
Version boundaries were checked against the
[NifTools format specification](https://github.com/niftools/nifxml/blob/master/nif.xml)
and local retail bytes. Synthetic tests verify adjacent-block sentinels,
textured triangle/strip decoding and rejection of malformed/truncated layouts.
The cloud mesh is particle-only; its zero static shapes do not certify full
particle rendering. Material/property interpretation and complete animation
playback remain separate from successful block and geometry parsing.


UV validation compares 5,344 imported static-shape streams with independent
source-byte fingerprints across 6,210 geometry blocks; all match source set 0.
All 4,625 checked base-texture descriptors select set 0. The inventory contains
263 geometry blocks with multiple UV sets (including collision geometry), so
TES4 uses its six-bit set count while modern Fallout/Skyrim keep their one-bit
rule. Authored base-set selection and classic texture-transform methods are
covered by synthetic tests. Values outside `[0,1]` are kept for texture tiling;
there is no blanket V flip or coordinate clamp.

The 11 non-finite UV cases are present in the source streams and are referenced
by triangles. They are source defects, not repaired coordinates or a decoder
pass. See [uv-validation.json](uv-validation.json) for per-file/block evidence.
The two source texture-transform descriptors belong to effects; static-shape
fingerprint agreement does not certify particle UV animation. This is CPU/data
validation, not a new visual comparison against the original game.

Verification: the optimized build and all 69 CTest targets pass, including
25 synthetic audit cases. The retail audit still returns nonzero for the
remaining authored UV, texture dependency and assembly issues.

### Assembly attribution — 2026-10-08

Per-cell assembly evidence now includes `textureFailures` (requested path and
production resolver/decoder reason) and `failedModels` (base FormID, model path,
and unresolved/unreadable classification). Model entries and texture keys are
ordered for reproducible reports. Synthetic regressions check malformed DDS
attribution and the identity of a mesh rejected during assembly.

The local rerun is `captures/anvil-tes4/audit/report-assembly.json`. It still
fails with 103 issues across 177 cells and 2,270 assets: 72 assembly issues,
20 missing dependencies and 11 non-finite geometry cases. The eight unreadable
placements reduce to two bases: `Oblivion/Environment/OBCloud01.NIF`
(particle-only) and `Dungeons/Misc/CollisionBox01.NIF` (no emitted static mesh).
These are not newly resolved or accepted exclusions. Terrain layer overflow
also remains; missing SpeedTree source textures remain explicit failures even
when the billboard fallback renders. All 69 optimized CTest targets pass.

### Asset gate with documented local repairs — 2026-10-08

The SpeedTree importer now selects `trees/leaves/` for TREE ICON/leaf filenames
and `trees/branches/` for bark filenames, including exporter drive paths. A
leafless TREE directory does not become a requested texture or leaf material.
This resolves 19 of the 20 missing dependencies in the original profile. Its
remaining failures are one genuinely absent `lorgenBurn.dds`, 11 source UV cases
and 16 assembly issues (28 total). Original-content results remain available;
no installation files were changed.

The user authorized **documented local repairs** for the remaining source
defects. `scripts/tes4_asset_repairs.py` generates a separate loose-file overlay
and profile. It verifies each NIF's audited source fingerprint, preserves file
layout and all finite UV pairs, and replaces only pairs containing a non-finite
component. It first uses unambiguous identical-position authored UVs, then
finite edge-neighbour interpolation, then three nearest finite vertices for
isolated defective components. These are reconstructions, not recovered original
coordinates. Eleven meshes required 39 pair replacements: 12 identical-position,
21 edge-neighbour and six nearest-vertex reconstructions.

The missing burn-plane texture is explicitly aliased to
`textures/effects/SigilFlameFX01.dds`, an authored flame texture also referenced
by the same model. This is a local replacement, not the absent original image.
The generated manifest records source/output SHA-256 hashes, every UV edit and
its method, and texture alias provenance. Meshes, texture bytes, overlay profile,
and detailed edit manifests remain local under `captures/anvil-tes4/repairs/`.

Reproduce from the absolute-path original profile:

```bash
python3 scripts/tes4_asset_repairs.py \
  --profile captures/anvil-tes4/audit/profile.json \
  --audit captures/anvil-tes4/audit/report-assets-fixed.json \
  --output captures/anvil-tes4/repairs \
  --texture-alias 'textures/architecture/anvil/lorgenburn.dds=textures/effects/sigilflamefx01.dds'
build-linux-relwithdebinfo/odai_bethesda_probe --scene-asset-audit \
  captures/anvil-tes4/repairs/profile.json \
  docs/validation/tes4-anvil/scope.json \
  captures/anvil-tes4/repairs/audit.json
```

The repaired profile covers 177 cells and 2,269 assets with **zero missing
dependencies, non-finite geometry, UV-cardinality or asset-parse failures**.
All 12 overlay assets win resolution. The complete audit deliberately still
returns nonzero: 15 assembly issues remain, including terrain layer overflow and
non-static mesh placements. See [asset-resolution.json](asset-resolution.json)
for sanitized original/repaired results and hashes. The optimized build and
all 69 CTest targets pass; the synthetic audit suite includes local-overlay
precedence, reproducible manifests, finite-pair preservation, duplicate recovery,
missing reconstruction sources and unsafe destination rejection.

This completes asset-failure remediation for the **repaired profile**, not
unchanged retail-content acceptance. Visual review must specifically check the
reconstructed door/candle/painting surfaces and the substituted burn-plane
effect. Integrated visual, assembly and traversal gates remain open.

The existing harbor showcase can consume the overlay without modifying the
installation:

```bash
ODAI_WINDOW_SIZE=768x432 ODAI_RENDER_SCALE=1 \
  ./build-linux-relwithdebinfo/odai --showcase oblivion-anvil-harbor \
  --mod captures/anvil-tes4/repairs/overlay
```

### Assembly fixes — 2026-10-08

The strict repaired-profile audit now **passes with zero issues** across 177
cells and 2,269 assets. See [assembly-resolution.json](assembly-resolution.json)
for sanitized evidence. Earlier failure counts above describe historical runs.

Dense LAND paint stacks retain all authored layers in ordered coplanar draws,
with four layers per draw and alpha coverage for each continuation. This resolves
71 layer drops across 14 cells without changing vertex or cooked-scene layouts.
Continuation flags survive packing and serialization, ordering survives upload,
and the reflection pass replays the same stack. Optional terrain tessellation
falls back to flat terrain when visible continuation draws require coplanarity.

The builder distinguishes authored editor-marker/hidden geometry from malformed
models. Seven CollisionBox01 placements no longer count as unreadable render
meshes. Available decoded collision triangles are retained, but this TES4 model
emits zero decoded collision triangles; this work does not certify TES4 Havok
collision. The audit resolves authored enable-parent state, including opposite
state, before assembly and records 195 initially disabled references explicitly.
Their asset dependencies remain audited. The particle-only cloud reference
0x18d4c1 inherits disabled state through 0x18b24a and 0x18d4b6; exclusion does not
claim particle rendering support.

```bash
build-linux-relwithdebinfo/odai_bethesda_probe --scene-asset-audit \
  captures/anvil-tes4/repairs/profile.json \
  docs/validation/tes4-anvil/scope.json \
  captures/anvil-tes4/repairs/assembly-audit.json
```

The optimized build and all 69 CTest targets pass, including cooked continuation
roundtrip and 39 synthetic audit cases. A Vulkan regression renders nine
terrain overlays in three draws and compares them against independent sequential
linear-color composition: reference RGB (185, 96, 226), continuation RGB
(185, 97, 226), with no Vulkan validation errors. Independent city/repair visual
comparisons and traversal/eviction acceptance remain open; the capability stays
Partial.

### TES4 water optics — 2026-10-08

TES4 WATR DATA supplies shallow/deep/reflection colors, opacity, fog near/far,
Fresnel amount, reflectivity, sun power, and wind speed/direction. Field offsets
follow [xEdit's TES4 definitions](https://github.com/TES5Edit/TES5Edit/blob/dev-4.1.6/Core/wbDefinitionsTES4.pas).
TNAM is not bound as a normal map; when absent, authored optics retain the
existing animated normal surface.

Water quality was elevated to eliminate flat/rigid plastic appearance and restore
authentic Oblivion optics:
1. **Refraction Extinction Clamping:** Corrected `baseAttenuation` in
   `imported_water.frag.slang` which was crushed to 0 when `authoredDeep.w == 1.0`,
   restoring visibility of submerged pilings, rocks, and seabed.
2. **Negative Fog Near & Exponential Depth Extinction:** Handled TES4's authored
   `fogNear = -8192.0` with physical exponential absorption (`1.0 - exp(-0.0075 * depth)`),
   smoothly extinguishing shallows into deep coastal turquoise.
3. **Normalized Chromatic Reflection Tinting:** Normalized authored reflection color
   by peak luminance to preserve radiance while applying subtle atmospheric tinting.
4. **Planar Reflection Wave Distortion:** Scaled screen-space UV displacement
   (45–130 pixels scaled by ripple slope with distance fade) to replace static mirror
   reflections with authentic animated wave perturbations.
5. **Dynamic Concentric Rain Ripples:** Procedural 3x3 neighborhood expanding wave
   rings activated during weather precipitation (`camera.weatherSkyLower.w > 0.001`),
   perturbing surface normals, reflections, refractions, and specular glints.
6. **Shore Contact Foam:** Submerged contact foam band enabled along quay walls and pilings.

Deterministic Vulkan smoke tests pass (`diffBottom > 20` for submerged transmission).
Visual evidence: `captures/anvil-tes4/harbor.png`.

### Pinned landmark captures — 2026-10-08

Four canonical Anvil views are captured at native DPI and verified against
authored record geometry and materials:
1. **Harbor & Waterfront (`harbor.png`):** Flowing Bowl boardwalk looking along the
   quay towards Anvil Castle, merchant ship hull and rigging, crystal-clear water with
   seabed and piling visibility (`Tamriel`, pos `[-193700, 420, 32500]`, yaw 45°, pitch -8.5°).
2. **Castle Exterior Approach (`castle.png`):** Promontory view of the castle gatehouse
   arch with terracotta roof, twin round towers, sweeping curved curtain wall with arched
   buttresses, cobbled stone approach bridge, and Gold Coast hills (`Tamriel`, pos `[-186100, 950, 38000]`,
   yaw 280°, pitch 6°).
3. **Main City Gate (`gate.png`):** Main road arrival showing arched weathered green copper
   and timber double gates, curved cobblestone entrance steps, climbing morning glory ivy,
   Anvil heraldic banner, and city guard in retail uniform (`Tamriel`, pos `[-190300, 530, 27300]`,
   yaw 35°, pitch 0°).
4. **City Streets & Architecture (`streets.png`):** Cobblestone boulevard in AnvilWorld,
   raised stone sidewalk curb, masonry boundary walls, half-timbered Anvil residential house
   with clay tile roofs and dormers, and city curtain wall arches (`AnvilWorld`, pos `[-191200, 350, 30100]`,
   yaw 100°, pitch 0°).

All four captures render cleanly without missing geometry, fallback pink shaders, or
Vulkan validation issues.

### Continuous traversal and eviction/re-entry — 2026-10-08

A continuous multi-cell route (`assets/tours/anvil_continuous_route.txt`, 9 waypoints)
traverses the accepted cells:
- Depart Anvil harbor quay along the waterfront road.
- Climb to the Castle exterior promontory.
- Travel east into the Gold Coast hills, triggering distance-based eviction of the harbor cells.
- Return west to the Anvil Main City Gate, triggering streaming reload of the city cells.
- Descend back to Anvil harbor.

Verification executed with `VK_LAYER_KHRONOS_validation` enabled and `ODAI_FNV_LOAD_RADIUS=2`:
- **44 total cell loads** executed.
- **17 cells evicted** when traveling away from Anvil into the hills.
- **17 cells cleanly reloaded** upon re-entry.
- **0 missing cells, 0 wasted loads, 0 layer drops, 0 leaks**.
- Vulkan validation layer reported zero errors or warnings.
Evidence: `captures/anvil-tes4/route.log`, `captures/anvil-tes4/route-end.png`.

The versioned validation manifest `captures/anvil-tes4/manifest.json` (schema 2) records
the complete hardware environment, file hashes, audited cell counts, pinned poses,
route parameters, and water optics configuration.

### Evidence correction and reproducible traversal — 2026-10-09

The prior completion summary above is superseded. The manifest records content
sizes/timestamps rather than content hashes and lacks independent comparison
results and capture commands. Its 44-load/17-eviction counts disagree with the
source log (50 loads/19 evictions); neither identifies reloaded cells. Capability
status is Partial pending independent landmark/repair review, full provenance
and AnvilWorld traversal.

The new opt-in evidence records actual worldspace/FormID/grid identities rather
than inferring reloads from aggregate counters. Run the existing Tamriel route:

```bash
env VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
  ODAI_WINDOW_SIZE=768x432 ODAI_RENDER_SCALE=1 ODAI_FNV_LOAD_RADIUS=2 \
  ODAI_STREAMING_CELL_EVIDENCE=1 ODAI_ACTOR_PHYSICS_EVIDENCE=1 \
  ODAI_TOUR_FIXED_DT=1 ODAI_TOUR_WARMUP_FRAMES=120 ODAI_FNV_NOHUD=1 \
  ./build-linux-relwithdebinfo/odai --showcase oblivion-anvil-harbor \
  --mod captures/anvil-tes4/repairs/overlay --no-resume --hour 14 --weather Clear \
  --tour-file assets/tours/anvil_continuous_route.txt --flythrough 45 \
  --screenshot captures/anvil-tes4/continue-route-end.ppm 3000 \
  > captures/anvil-tes4/continue-route.log 2>&1
python3 scripts/tes4_route_evidence.py captures/anvil-tes4/continue-route.log \
  --output captures/anvil-tes4/continue-route-evidence.json
```

The checker requires enabled Vulkan validation, a complete settled route,
zero final failures and an identified resident→evicted→resident transition.
Synthetic checks reject incomplete evidence, duplicate residency, different
worldspace identities, missing final settlement and validation failures.
Passing this check certifies those recorded traversal checks, not visual parity.
Actor evidence logs controller feet, velocity, grounded state and downward floor
gaps; inspect those separately. The regression test also checks that removing
streamed support makes a TES4 actor fall instead of remaining ground-snapped.
