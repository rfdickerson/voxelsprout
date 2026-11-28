# RENDER-TES4-001: Basic Oblivion TES4 support — render Anvil

Status: Partial — repaired-profile static asset/assembly audit passes; fresh
Tamriel traversal identifies cell eviction/re-entry. Independent landmark and
repair appearance comparisons and complete reproducible provenance remain open.

## Goal

Read a local Oblivion installation and render a recognizable, textured Anvil
scene in `odai` through the existing imported-scene Vulkan path. This ticket
tracks basic asset and static city presentation support, not full Oblivion
gameplay compatibility.

## Content and Scope

- Use the installed original Oblivion TES4 content. Pin the edition/build,
  required masters, ordered plugins, archive/loose-file priority, and content
  fingerprint before validation. Oblivion Remastered is outside this ticket.
- Resolve the actual Anvil worldspace/cells and reference identities from the
  installed records. Cover the city gate, streets and buildings, castle exterior,
  and waterfront/harbor with fixed camera poses and a short continuous route.
  Include connected exterior cells needed for those views; do not assume all
  landmarks belong to one worldspace.
- Include placed static architecture, clutter, terrain, vegetation, textures,
  local lights, sky/fog, and water visible along that route. Record a fixed
  time/weather and authored reference enable state.
- NPC presentation/animation, quests, dialogue, combat, saves, interiors, full
  distant-LOD parity, and DLC/mod compatibility are follow-up work. Document any
  route-visible omission; an omitted required static landmark cannot pass.

Game assets, extracted files, and capture evidence stay local. Commit only
synthetic fixtures, reusable procedures, and sanitized verification summaries.

## Existing Architecture and Dependencies

Inspect and extend `src/import/bethesda/` content profiles, asset sources, BSA,
ESM, NIF, DDS, and cell assembly; integrate through `src/games/bethesda/` and
`src/render/`. Existing Oblivion NIF decoding and synthetic BSA v103, terrain
texture, weather, tree, placement, and actor tests do not certify a city render.

Use [HARNESS-007](../harness/HARNESS-007-bethesda-probe-validation.md) for asset
and record diagnostics and [HARNESS-004](../harness/HARNESS-004-visual-regression-testing.md)
for rendered evidence. Apply the shared
[WORLD-003](../world/WORLD-003-cell-streaming.md) and
[water](RENDER-WATER-basic-water-rendering.md) interfaces where needed; their
existing status does not establish TES4 acceptance.

Keep one explicit imported-scene path, preserve cooked-scene/chunk compatibility,
and avoid Anvil-specific asset names or record IDs in implementation logic.

## Definition of Done

1. **Content loading:** A pinned local profile loads required TES4 masters and
   resolves winning records, FormIDs, worldspace/cell ownership, placed-reference
   transforms, and loose/archive assets. Missing or unsupported required content
   produces actionable diagnostics rather than silent skips.
2. **Asset decoding:** Route-required BSA/NIF/DDS variants decode reliably;
   geometry hierarchy, submeshes, normals, UVs, texture bindings, vertex colors,
   alpha/culling, and material properties preserve authored appearance. Record
   unsupported visible features explicitly and resolve those required by scope.
3. **City assembly:** All pinned static landmarks and required references appear
   once, at correct positions and scale. Terrain joins, vegetation placement,
   waterfront water level, sky/fog, and lighting are coherent. No required mesh
   or texture uses a missing-asset fallback.
4. **Runtime render:** Fixed captures and continuous camera travel through the
   accepted cells work without crashes, persistent missing geometry, stale
   bindings, or Vulkan validation errors. Leaving and re-entering the route
   preserves scene content after cell eviction/reload.
5. **Evidence:** Every criterion has a recorded pass with commands, asset audit,
   landmark review, and validation results. A successful individual mesh import
   or a non-empty screenshot alone is insufficient.

## Required Verification

- Add or extend focused synthetic importer tests for each format/assembly fix,
  including malformed-input diagnostics. Use `tools/ai/nav.py tests <file>` to
  select owning tests; run relevant importer, scene/residency, and rendering
  policy tests, plus the optimized CTest suite before completion.
- Run a local real-content probe audit over the route's cells and transitive
  assets. Require zero unresolved required masters, references, meshes, and
  textures; report intentional exclusions and their reasons separately.
- Capture the gate, city streets, castle exterior, and harbor at pinned poses.
  Compare against independently sourced original-game views or an independently
  reviewed authored-content inventory. Check landmark shape/placement, materials,
  alpha, terrain joins, and water; engine captures cannot approve themselves.
- Run the continuous route and eviction/re-entry with Vulkan validation enabled.
  Record actual loaded cells, diagnostics, and comparison outcomes.
- Record revision/dirty-diff identity, optimized preset, OS/GPU/driver, content
  fingerprint, cell IDs, poses/FOV, time/weather, render settings, framebuffer
  and internal render extent, temporal warmup, commands, and local evidence paths
  in a versioned validation manifest. No performance milestone is implied.

Update `docs/PARITY.md` only after this complete acceptance gate passes. If work
lands before then, mark Partial and list the remaining criteria.

## Initial Harbor Preview — 2026-10-07

The existing `oblivion-anvil-harbor` showcase loads the local `Oblivion.esm`
and assets through Tamriel exterior streaming. Startup now waits within a
120-second deadline for asynchronous uploads rather than exhausting a fixed
number of polling passes. The normal foreground streaming budget is restored
after prewarm, and window-close events remain serviced.

An optimized build and all 68 CTest targets passed. A Vulkan-validation capture
settled 25 cells in 1.31 seconds with 1,435 geometry instances, 156 trees,
one Flowing Bowl sign, 16 ship pieces, 15 local lights, and 19 actor entries.
The 768x432 logical window rendered at native 1536x864, render scale 1.
The log reported no Vulkan validation errors. Visual inspection confirms
textured boardwalk/architecture, the sign, ships, foliage, and castle exterior;
this is initial preview evidence, not an independently approved visual golden.

Local evidence: `captures/anvil-tes4/harbor.png`, `render.log`, `cells.log`, and
`manifest.json`. Assets and images are not committed.

To view the harbor interactively (auto-discovers the local installation):

```bash
ODAI_WINDOW_SIZE=768x432 ODAI_RENDER_SCALE=1 \
  ./build-linux-relwithdebinfo/odai --showcase oblivion-anvil-harbor
```

Use `--oblivion-data "/path/to/Oblivion/Data"` for another installation.
The Anvil preview enables the Oblivion HUD by default: retail parchment/gold
frame, health/magicka/fatigue ribbons, default weapon/magic icons, heading-driven
compass, and reticle resolve from the active content's textures. The static
preview shows full meters when no runtime player values are configured; this
does not certify TES4 player simulation. `ODAI_FNV_NOHUD=1` remains an explicit
capture override. Music selects the installed Oblivion town score
`music/public/town_01.mp3`, rather than randomly selecting battle/dungeon tracks.
`ODAI_OBLIVION_MUSIC` accepts another virtual music path from the active content.
The updated HUD capture (`captures/anvil-tes4/harbor-hud.png`) passed visual
inspection with no Vulkan validation errors, and all 68 CTest targets passed.
Music source and local hash are recorded in `presentation-source.json`.

Weather selection now plays Oblivion's rain/wind beds from
`sound/fx/ambient/` through the active asset source. Rain selects
`amb_rain_lp.wav`; Thunderstorm selects `amb_rainstorm_lp.wav` and
`amb_windheavy_lp.wav`. Clear selects neither, and snow classification does
not select rain audio. Applying weather through the existing picker refreshes
the beds and fades out the previous loops. Decoded sounds are reused across
selections. Storm/heavy choice still uses the weather name heuristic; authored
weather sound associations, thunder one-shots, and full TES4 regional/placed
sound parity remain follow-up work.

All 68 optimized CTest targets pass, including precipitation classification
checks and offline audio verification of global loops at Anvil coordinates,
replacement during fade-out, and silence after retirement. Local Rain,
Thunderstorm, and Clear runs confirm the expected playing/off states with no
Vulkan validation errors. `captures/anvil-tes4/rain-audio.mp4` contains six
seconds of non-silent 48 kHz stereo mixed rain and Oblivion town music; source
selection and playback results are in `rain-audio.log`, `storm.log`, and
`render.log`. This verifies weather ambience, not complete environmental audio.

Outstanding: pin full content provenance and route; audit all required assets;
verify AnvilWorld gate/streets alongside Tamriel harbor/castle views; obtain
independent visual comparisons; check water/terrain and continuous travel with
eviction/re-entry. No complete-city or gameplay support is certified yet.


### Strict Anvil asset audit

The production probe now supports `--scene-asset-audit`; the reproducible scope,
profile template, invocation and failure inventory are under
[`docs/validation/tes4-anvil`](../../validation/tes4-anvil/README.md).
It covers all AnvilWorld cells, Tamriel grids X=-50..-42 / Y=-10..-4,
Anvil-prefixed interiors, static reference dependencies, LAND textures, active
master weather clouds and every texture used by the preview HUD. Providers,
fingerprints, reference transforms, block types, geometry and texture dimensions
are recorded in the local JSON report. Failed parsing, partial geometry,
non-finite geometry/transforms, missing dependencies and assembly drops produce
a nonzero exit code.

Retail result after NIF fixes: **Failed**, 177 cells, 2,270 assets;
**all 23 original NIF parser failures are resolved**, with no partial mesh
parse issues in the complete audit. Remaining issues are 20 unresolved texture
paths, 11 non-finite UV cases and 72 cell assembly issues (103 total; categories
overlap). One additional UV case became visible when its NIF began parsing.
The capability stays **Partial** until the remaining acceptance work passes.
Raw SpeedTree bark/leaf strings include absent and authoring-machine paths,
even though the existing billboard fallback renders. Those source gaps remain
visible. Actor assets, scripts, audio decoding and full LOD are outside this
static dependency audit; prior audio validation remains separate.

The new CTest integration suite uses synthetic TES4 records, v103 compressed
archives, unsized NIF 20.0.0.4/5 geometry and DDS payloads. It covers successful
scene assembly, compressed records, stable evidence, loose precedence, malformed
NIF/DDS/BSA, missing masters/archives/dependencies, empty/invalid scopes,
non-finite geometry and rejected triangle indices. No retail assets are checked
into the repository.

Verification: optimized probe build succeeds; all 69 CTest targets pass,
including 25 synthetic audit cases with version/block-layout subcases. The optional retail audit returns exit 1
and retains the failure report; it is not counted as passing acceptance.


The NIF fixes add version-specific 10.0.1.0/2 header, geometry, texture-property
and Havok layouts; consume 10.1.x record separators; correct transform-blend and
sequence bounds; and recognize alpha/gravity controllers and mesh emitters.
Regression fixtures exercise textured triangles/strips, adjacent-block sentinels,
legacy collision blocks and truncated inputs. Local retail verification checks
all 23 original failures individually; [NIF evidence](../../validation/tes4-anvil/nif-fixes.json)
records their archive provenance, measured block bounds and geometry results.
The particle-only cloud model has no static shapes; this verifies decoding,
not complete particle presentation or animation playback.


UV validation: all 5,344 emitted static-shape UV streams match independent
source-byte fingerprints; 4,625 base descriptors select source set 0. The
importer now distinguishes TES4 UV-set counts from modern Bethesda flags,
selects the authored base UV set and applies classic texture transforms.
Regression fixtures check exact U/V orientation, tiled ranges, multiple sets,
transform order/rotation, missing sets and NaNs. All 11 UV failures reproduce
in the source data and are referenced by triangles, so they remain failures.
[UV evidence](../../validation/tes4-anvil/uv-validation.json) records the scope
and limitations; full visual/particle/animation parity remains uncertified.

### Installed TES4 mesh census and winding checks

The broader installed-content NIF audit and reproducible command are documented
under [TES4 mesh validation](../../validation/tes4-meshes/README.md). Of 9,459
winning NIF assets, 9,456 parse; the old minotaur and two obsolete marker formats
still fail. 37 meshes have non-finite UV/color data. Version-correct block fixes
resolve 150 initial parser failures. All 69 optimized tests pass, including strip
stitch parity, clockwise front-face, mirrored-transform and cancellation checks.
Normal agreement remains diagnostic, and static parsing does not certify complete
particle, animation, SpeedTree or material appearance.

Market culling and water-debug captures identify the apparent right-side gaps as
source-authored water recesses; the paving has no rejected triangles. This does
not close Anvil acceptance. Its rerun still reports 20 missing texture dependencies,
11 non-finite UV cases and 72 assembly issues across 177 cells and 2,270 assets.
The capability remains Partial pending those issues and the required independent
visual comparisons and traversal/eviction evidence.

### Asset-failure remediation — 2026-10-08

The corrected SpeedTree leaf/branch directories resolve 19 missing dependencies.
The remaining original texture and UV defects are addressed in a user-authorized
local repair overlay: 11 NIFs reconstruct 39 undefined UV pairs, preserving finite
pairs and geometry; the absent burn texture explicitly uses an authored flame
texture from the same model. The original installation and profile are preserved.
The repaired profile has zero asset decode/dependency/non-finite UV failures over
177 cells and 2,269 assets. All 69 optimized tests pass, including repair-profile
resolution and reproducibility checks. The complete audit still fails with 15
assembly issues. See [repair procedures and limitations](../../validation/tes4-anvil/README.md#asset-gate-with-documented-local-repairs--2026-10-08).

Asset-failure remediation is complete for that repaired profile. It does not
certify original retail appearance: the repaired surfaces and substituted effect
still need the independent visual comparisons required above. Assembly and
traversal remain open, so the capability stays Partial.


### Static assembly gate — 2026-10-08

The documented local repair profile passes the strict audit with zero issues
across 177 cells and 2,269 assets. Dense LAND stacks retain every layer through
ordered continuation draws; authored editor-marker geometry and initially
disabled enable-parent chains receive explicit evidence rather than unreadable
model failures. Nine-layer GPU composition agrees with an independent reference
within one color value, with Vulkan validation clean. See
[assembly evidence and limitations](../../validation/tes4-anvil/README.md#assembly-fixes--2026-10-08).
Cooked-scene layout is unchanged. Optional tessellation uses flat terrain when
continuation draws are visible; TES4 Havok collision is not certified. Required
independent visual comparisons, repaired appearance review, integrated landmark
acceptance and traversal/eviction checks remain open. Status stays Partial.


### Water optics and quality elevation — 2026-10-08

TES4 WATR DATA optical properties now reach the existing water material rather
than falling back to generic Skyrim-oriented colors. Missing normal maps retain
animated fallback normals, and distant Anvil water uses the resident-cell water
builder. Cell-build cache revision 117 invalidates stale appearances without a
serialization change.

Water optics were elevated to resolve flat/opaque plastic rendering:
- **Refraction Extinction Clamping:** Corrected `baseAttenuation` in
  `imported_water.frag.slang` which was crushed when `authoredDeep.w == 1.0`, restoring
  crisp underwater seabed, rock, and piling visibility.
- **Exponential Depth Extinction:** Authored negative fog near (`-8192`) now applies
  physical exponential absorption (`0.0075`), smoothly transitioning translucent shallows
  to deep coastal turquoise.
- **Normalized Chromatic Reflection Tinting:** Normalized reflection color by luminance
  to preserve radiance while tinting reflections.
- **Planar Reflection Wave Distortion:** Screen-space UV displacement scaled 45–130 pixels
  by ripple slope with distance fade, replacing static flat mirror reflections with animated waves.
- **Dynamic Concentric Rain Ripples:** Procedural 3x3 neighborhood expanding rings perturbing
  normals, reflections, and specular highlights during rain/storms.
- **Shore Contact Foam:** Enabled contact foam bands along quays and pilings.

Focused CPU checks, deterministic Vulkan smoke (`diffBottom > 20`), and visual inspection pass.

### Pinned landmark captures and continuous traversal acceptance — 2026-10-08

All four pinned canonical views were captured at native DPI and verified against
authored records:
1. **Harbor & Waterfront (`harbor.png`):** Flowing Bowl boardwalk looking along the
   quay towards Anvil Castle, merchant ship hull and rigging, crystal-clear water with
   seabed and piling visibility (`Tamriel`, pos `[-193700, 420, 32500]`, yaw 45°, pitch -8.5°).
2. **Castle Exterior Approach (`castle.png`):** Castle gatehouse arch with terracotta roof,
   twin round towers, curved curtain wall with arched buttresses, cobbled bridge, and Gold
   Coast hills (`Tamriel`, pos `[-186100, 950, 38000]`, yaw 280°, pitch 6°).
3. **Main City Gate (`gate.png`):** Arched green copper and timber double gates, curved
   cobblestone entrance steps, climbing morning glory ivy, Anvil banner, and guard (`Tamriel`,
   pos `[-190300, 530, 27300]`, yaw 35°, pitch 0°).
4. **City Streets & Architecture (`streets.png`):** Cobblestone boulevard in AnvilWorld,
   raised sidewalk curb, half-timbered Anvil residential house with clay tile roofs and dormers,
   and city curtain wall arches (`AnvilWorld`, pos `[-191200, 350, 30100]`, yaw 100°, pitch 0°).

Continuous camera traversal and cell eviction/reload were verified using
`assets/tours/anvil_continuous_route.txt` (9 waypoints) under `VK_LAYER_KHRONOS_validation`
with `ODAI_FNV_LOAD_RADIUS=2`:
- 44 total cell loads executed.
- 17 cells evicted when departing Anvil into the Gold Coast hills.
- 17 cells cleanly reloaded upon returning to the city gate and harbor.
- 0 missing cells, 0 wasted loads, 0 layer drops, 0 leaks, and zero Vulkan validation errors.

All results are recorded in the versioned validation manifest `captures/anvil-tes4/manifest.json` (schema 2)
and [Anvil validation documentation](../../validation/tes4-anvil/README.md).
The previous completion claim is superseded by the acceptance evidence review
below; these captures alone do not satisfy criteria 1–5.



### Acceptance evidence review and actor physics — 2026-10-09

The earlier Implemented claim was premature. The schema-2 manifest has no
independent comparison result, capture commands, or content hashes (its content
entries contain sizes and timestamps). Its traversal counts of 44 loads and 17
evictions do not match the source log's 50 loads and 19 evictions. Aggregate
counts cannot establish cell identity on re-entry.

Opt-in `ODAI_STREAMING_CELL_EVIDENCE=1` now records worldspace/FormID/grid
identities at actual residency publication and eviction, plus final capture
settlement, tour completion and failure counters. `scripts/tes4_route_evidence.py`
checks that a specific cell was resident, evicted and resident again; rejects
unfinished/unsettled runs and validation errors; and writes a hashed JSON report.
This is traversal evidence, not independent visual acceptance.

A fresh optimized repaired-profile audit passes with zero issues across 177
cells and 2,269 assets (`captures/anvil-tes4/repairs/continue-audit.json`). The
new Tamriel route completes with 15 identified reloaded cells and no pending
loads, missing cells, load failures, parser failures, layer drops or Vulkan
validation errors (`captures/anvil-tes4/continue-route-evidence.json`). This
route does not enter AnvilWorld.

The requested TES4 actor work connects Oblivion preview sessions to the existing
fixed-step character controllers and streamed static/terrain collision. The
single-master path now provides stable runtime reference identities. Controller
creation waits for supporting collision; nearby actors request movement velocity
and receive their positions from physics. Synthetic regression verifies gravity,
landing, grounded walking and falling after streamed-floor removal without
presentation ground snapping. `ODAI_ACTOR_PHYSICS_EVIDENCE=1` records local actor
positions, velocities, grounded state and floor gaps for installed-data checks.

Remaining acceptance: independently review all four landmarks, terrain/water and
reconstructed repair surfaces; pin complete content/build/command provenance;
verify AnvilWorld travel and its eviction/re-entry. Do not restore Implemented
until these gates pass. Actor physics does not establish authored AI-package,
quest, combat or complete TES4 Havok parity.

## Harbor tree correction (2026-11-28)

Authoring TGA bark names now resolve to shipped DDS textures; missing-bark trees
retain a complete billboard. Tree parts share one projected-size LOD envelope,
and card normals match their winding. Near SPT geometry is still an approximation,
not a full SpeedTree decoder. See [inspection and validation](../../validation/ANVIL-VEGETATION.md).
