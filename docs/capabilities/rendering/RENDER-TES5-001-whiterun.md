# RENDER-TES5-001: Render Whiterun from TES5

Status: Planned — parent acceptance contract; existing TES5 support has not been
certified against this specification.

## Goal

Render a complete, recognizable Whiterun scene in `odai` from imported Skyrim
content, including the exterior approach, city districts, skyline, and selected
interiors. Geometry, materials, environment, and visible actors must agree with
the authored content and remain correct while the camera travels through the
scene. A single attractive screenshot or successful asset import is insufficient.

This is the parent capability for the TES5 compatibility work needed by this
scene. Child capabilities should establish reusable format and runtime behavior;
they must not special-case Whiterun record IDs, asset names, or mod directories.
Completing this parent establishes the bounded scene below, not full Skyrim
gameplay or compatibility with every TES5 asset.

## Acceptance Scope and Content Profile

- The initial edition is Skyrim Special Edition, matching the existing content
  profile game type. Pin the installed game build and all required masters;
  do not infer Original Edition or all Anniversary Edition content support.
- The default real-content profile is JK's Skyrim + SMIM, using the local
  `captures/jk-skyrim-showcase/profile.json`. Record exact mod versions, plugin
  order, asset-layer priority, required patches, and the resolved fingerprint.
  The path is a local convenience, not an implementation dependency.
- Include the exterior approach and gate, the market/Plains District, Gildergreen
  and Wind District, the Cloud District and Dragonsreach exterior, views outward
  over the walls, and the interiors of Dragonsreach and the Bannered Mare.
- Include terrain, architectural meshes, clutter, vegetation, visible distant
  scenery, water, local lights, and environmental effects encountered on the
  accepted route. Include representative NPC body/head/hair/equipment rendering
  and idle animation; full schedules, dialogue, combat, and quests are separate.
- Pin a non-combat, non-siege world state, including enable-state inputs and actor
  placements. Record this setup explicitly rather than claiming a full new-game
  simulation. An intentional authored absence must be distinguishable from an
  unresolved or skipped reference.
- A vanilla comparison is optional diagnostic evidence, used when explicitly
  requested; it is not the default scene run or a substitute for the modded gate.

Exact worldspace/cell identities, reference IDs, weather records, and camera poses
must be resolved from the pinned local content, not guessed from names. Keep
retail/mod assets, extracted content, and captures local. Commit only authored
synthetic fixtures, procedures, and sanitized verification summaries.

## Dependencies and Child Capability Boundaries

The rows below are work packages within this parent, not claims that separately
numbered child specifications already exist. When extracting a child capability,
link it here, declare `RENDER-TES5-001` as its parent, and retain traceability to
these acceptance IDs. A child may cover more games or scenes; its completion
does not replace the parent's integrated Whiterun verification.

| Acceptance ID | Child work package | Required result in Whiterun |
|---|---|---|
| WR-A | TES5 content, profile, and reference resolution | Winning records, masters/FormIDs, worldspace/cell ownership, persistent and temporary references, transforms, enable state, and loose/archive assets resolve consistently. JK additions/overrides and SMIM replacements actually reach the scene. |
| WR-B | TES5 NIF geometry and scene assembly | Required mesh variants, submeshes, hierarchy/instance transforms, normals/tangents, vertex colors, bounds, sidedness, and culling preserve authored shape and placement. No missing roofs, inverted surfaces, duplicate references, or collapsed meshes. |
| WR-C | TES5 textures and materials | Authored UVs, texture sets/overrides, sampling, color space, mip chains, normal/specular response, emissive surfaces, cutout and blended alpha render correctly. Required shader flags/controllers are inventoried; unsupported visible features are blockers, not silently flattened materials. |
| WR-D | TES5 terrain, vegetation, and distant scenery | LAND geometry/layers and blending, applicable worldspace inheritance, grass/trees, and object/tree/terrain LOD used by the route preserve terrain seams and the city silhouette. Near/distant handoff has neither holes nor persistent double geometry. |
| WR-E | TES5 environment and effects | Pinned daylight, night, and overcast conditions drive appropriate sky, sun, fog, ambient light, shadows, and local lights. Water and visible animated environmental effects preserve placement, transparency, occlusion, and temporal behavior. |
| WR-F | TES5 actor presentation | Representative imported NPCs retain body/head/hair, skinning, equipped clothing/armor/weapons, material bindings, and looping idle animation without missing parts, invalid poses, or detached equipment. |
| WR-G | TES5 residency and scene transitions | Continuous camera travel, cell eviction/re-entry, and exterior/interior scene changes preserve scene identity, material bindings, lighting, and bounded resource ownership. |

Existing supporting contracts:

- [HARNESS-004](../harness/HARNESS-004-visual-regression-testing.md): rendered
  verification, and [HARNESS-007](../harness/HARNESS-007-bethesda-probe-validation.md):
  asset/record assertions and diagnostics.
- [WORLD-003](../world/WORLD-003-cell-streaming.md): shared streaming behavior;
  its Morrowind acceptance does not certify TES5 worldspaces or references.
- [RENDER-WATER-001](RENDER-WATER-basic-water-rendering.md) and
  [RENDER-GI-001](RENDER-GI-001-global-illumination.md): applicable shared rendering
  contracts. This parent neither promotes them nor requires unrelated acceptance
  scenes to pass before Whiterun can be verified.
- [PERF-001](../performance/PERF-001-120hz-frame-pacing.md) and
  [PERF-002](../performance/PERF-002-multithreaded-game-updates.md): performance
  work tracks. Rendering acceptance here does not imply their completion.

TES3 terrain/texture capabilities are regression dependencies for shared changes,
not evidence that their TES5 equivalents are implemented.

## Architecture Constraints

Use the existing profile/VFS and Bethesda import interfaces in `src/import/`,
the runtime state in `src/bethesda/`, scene/streaming integration in
`src/games/bethesda/`, and the single imported-scene Vulkan path in `src/render/`.
Existing Skyrim LOD, animation, persistent-reference, and showcase support are
starting points to inspect, not proof of acceptance.

Keep renderer control flow and barriers explicit. Preserve cooked-scene and
streamed-chunk compatibility unless a real layout change requires versioning and
tests. Do not add a separate Whiterun renderer, bespoke city mesh, generalized
render graph, or executable mod/plugin system.

## Required Validation Manifest

Before claiming any real-scene gate passes, create a versioned local manifest
and record its digest in the verification summary. It must contain:

- Build revision and dirty-diff identity, optimized build preset, OS, GPU/driver,
  content fingerprint and versions, ordered plugins and asset providers.
- Worldspace/cell and reference identities, initial world state, route poses,
  projection/FOV, weather/time, animation seed/time, and temporal warmup policy.
- A 768x432 logical window, render scale 1, native-DPI framebuffer dimensions,
  and actual internal render extent. No forced smaller render extent. Record
  exposure, shadows, GI, LOD distances, residency budgets, and all other settings
  that affect the comparison; baseline acceptance disables dynamic resolution.
- A coverage inventory of visible record/mesh/material/effect classes, named
  landmark/reference checks, expected asset provenance, and intentional absences.
  Include at least one JK-added/overridden reference and one SMIM mesh replacement.
- Expected image regions, approved reference captures, numerical tolerances and
  narrowly bounded temporal masks. Freeze these before evaluating candidate
  output; every required feature must have an unmasked assertion or review.
- Exact commands, route timing, expected transitions, artifact paths, test names,
  and a pass/fail/unverified result for every acceptance ID and scenario below.

Use matched captures from the original game with the same content/state as the
real-scene reference where available. Review geometry, placement, mapping, alpha,
lighting direction, and scene composition; do not demand pixel-identical tone
mapping from different renderers. Record reference provenance and any unavoidable
differences. Candidate engine captures cannot approve themselves as goldens.
An unavailable reference or missing comparison remains unverified.

## Verification Scenarios

These are required future verification, not tests or results added by this spec.

| Scenario | Procedure and pass criteria |
|---|---|
| WR-VAL-001: Content audit | Audit every cell/reference and transitive render asset needed by the route against independently recorded expectations. Require zero unresolved required masters, references, meshes, textures, or unsupported visible material/effect classes; verify winning plugin/layer provenance and authored disabled/deleted references. Report source identity and reason for every exclusion. A fallback or silent skip is a failure. |
| WR-VAL-002: Landmark captures | Capture the approach/gate, market, Gildergreen, Dragonsreach exterior, outward skyline, and both interiors at fixed poses. Every named landmark and manifest image region must pass comparison/review. Check near detail and wide composition for missing parts, misplaced geometry, terrain seams, texture mapping, culling, alpha, and distant silhouette. A non-empty image does not pass. |
| WR-VAL-003: Materials and environment | Capture the exterior route at pinned daylight, night, and overcast conditions; inspect both interiors with their authored lights. Include close views of stone/wood/metal, cutout vegetation, a blended surface, emissive/light sources, and route water/effects. Verify normal/specular response, light/shadow orientation and occlusion, fog/sky, and timed effect motion against the manifest. Required classes absent from a wide shot need a dedicated view. |
| WR-VAL-004: Actors | Capture at least two distinct NPC presentations covering ordinary clothing and armor/equipment, plus visible hair/skin alpha where applicable. Render a complete idle loop and inspect multiple poses for skinning, seams, equipment attachment, alpha, and shadows. Pin actors deterministically; successful actor record loading alone does not pass. |
| WR-VAL-005: Travel and residency | Run a continuous approach-to-city-to-Dragonsreach camera route and return, with explicit scene transitions wherever the source worldspaces require them. Visit and leave both interiors. Cross actual cell and near/LOD boundaries, move far enough to observe eviction, then revisit the same poses. Repeat three times. Require identical expected reference/material identities after settling, no persistent omissions/duplicates, stale light/history from another scene, invalid GPU bindings, crash, or hang. Review motion captures for flicker, holes, and abrupt incorrect LOD swaps. |
| WR-VAL-006: Fresh/cached loading | Repeat the fixed captures after a fresh process with cold caches and with warm caches. Require the same resolved content, reference set, material bindings, and images within frozen tolerances. Synthetic profile/asset-change checks must reject stale decoded/cooked/GPU identities. A cache hit cannot hide missing source support. |
| WR-VAL-007: Runtime health and cost | Run the route in Release or RelWithDebInfo, separately from Vulkan validation runs. Record cold/warm load times, CPU/GPU frame p50/p95/p99/max, streaming publication stalls, draw/triangle counts, and CPU/GPU resident bytes. Stay within the declared residency budget; after each completed loop and cleanup, live reference/resource counts must return to the same bounded steady set. No monotonic resource growth, device loss, or unexpected allocation failure. Performance numbers establish a baseline, not a claim of 120 Hz. |

Free-camera/tour input and deterministic actor/state setup are permitted because
this is a rendering capability. They must use normal content loading, scene
assembly, residency, and drawing. Preloading everything, substituting a flattened
scene, disabling required effects, or teleporting between all capture poses
cannot satisfy travel/residency acceptance. Door activation and collision-driven
player travel belong to gameplay capabilities; rendering the source/destination
spaces and their transition correctly remains required here.

## Automated Verification

Add or extend focused, redistributable synthetic tests as each child is implemented:

- Records/profile fixtures for overrides, persistent/temporary ownership,
  enable/deletion state, worldspaces, transform composition, and asset precedence.
- NIF/material/texture and LAND fixtures with independently specified geometry,
  UV/color/alpha samples, terrain blends, malformed inputs, and required variants.
- GPU image-region checks for opaque/cutout/blended materials, lighting/shadows,
  water/effects, skinned poses, and LOD boundaries through normal import/upload/draw.
- Residency/transition fixtures for deduplication, eviction/re-entry, shared
  resources, changed profiles, cache invalidation, and temporal-history reset.

Run the owning focused tests, relevant Vulkan smoke/image checks with zero
validation errors, then the full CTest suite before promotion. Run relevant CPU
fixtures under ASan/UBSan with no failures. Preserve existing cross-game import,
serialization, animation, residency, bindless, GPU-arena, and render-policy
coverage. Policy-only tests cannot replace pixels; skipped GPU or unavailable
real-content checks remain unverified. Real-data runs stay optional for portable
CI, but are mandatory evidence for this parent's Implemented status.

## Out of Scope

- Main/side quests, Papyrus completeness, dialogue, combat, AI schedules,
  navigation, player collision, inventory interaction, and gameplay save parity.
- Siege/destruction variants, every Whiterun interior, all Skyrim regions,
  arbitrary weather transitions, and all mods or editions.
- Exact proprietary renderer reproduction, ENB/ReShade or script-extender
  effects, new rendering architectures, or an additional frame-rate target.

These exclusions do not permit dropping visible static content or required
rendering features from the pinned route to make acceptance pass.

## Definition of Done

Mark RENDER-TES5-001 Implemented only when:

1. WR-A through WR-G have linked implementation/test evidence and no remaining
   blocker within the declared scene scope, whether or not split into children.
2. WR-VAL-001 through WR-VAL-007 pass against the pinned JK's Skyrim + SMIM
   profile, including all landmarks, both interiors, actors, environment states,
   continuous travel, and fresh/cached loads.
3. Focused tests, rendered assertions, Vulkan validation, sanitizers, and the
   full CTest suite pass without weakening existing acceptance requirements.
4. A reviewed verification summary records manifest identity, per-gate results,
   image/reference review, performance/resource evidence, and local artifact
   locations. No required gate is waived, skipped, or labeled unverified.
5. The final diff is reviewed and `docs/PARITY.md` is updated with the verified
   status and evidence link.

Keep Planned until implementation is assessed against these gates. Use Partial
when only some gates pass, naming the remaining blockers. Completing child unit
tests or an earlier Skyrim showcase does not automatically complete this parent.
