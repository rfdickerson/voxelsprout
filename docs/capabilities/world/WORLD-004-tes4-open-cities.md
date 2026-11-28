# WORLD-004: TES4 Open Cities — seamless Anvil harbor and city

Status: Partial — Anvil composition, open gate geometry and source-cell evidence
are available; physical traversal, persistent-state reload, independent visual
review, composed-output audit and streaming-budget acceptance remain open.

## Goal

Make the outside and inside of Oblivion city walls one continuous playable
environment, providing the experience of Open Cities. The first acceptance route
starts in Anvil harbor, approaches the city gate, passes through it, and continues
among the full-detail buildings inside Anvil's walls without a loading screen,
teleport, scene replacement, or camera discontinuity.

Buildings inside the walls must be visible at full mesh detail from outside
where the gate opening and sightlines permit. A distant city silhouette or
separate AnvilWorld showcase does not satisfy this capability.

## Dependencies and Current State

- [RENDER-TES4-001](../rendering/RENDER-TES4-001-anvil.md): TES4 assets and Anvil
  static assembly; its remaining visual acceptance applies to this route too.
- [WORLD-003](WORLD-003-cell-streaming.md): residency, eviction/re-entry and
  persistent reference state.
- [WORLD-002](WORLD-002-interior-cell.md): retain normal building-interior
  transitions; this ticket changes city exterior boundaries.
- Existing imported-scene rendering, TES4 worldspace records, content profiles,
  streamed collision and actor movement.

The current Anvil evidence covers Tamriel traversal and separate AnvilWorld
landmarks; it does not establish a seamless harbor-to-city crossing. Inspect the
existing `src/import/bethesda/worldspace_composition.h` helpers and their callers
before extending composition. Their existence alone does not prove acceptance.

## Scope and Implementation Constraints

- First deliver Anvil; structure the composition policy so other TES4 walled
  cities can be configured later without hard-coded Anvil asset names/FormIDs.
  Completion here does not certify every Oblivion city.
- Pin a local original Oblivion profile, ordered plugins, asset priority and
  content hashes. Open Cities describes the desired behavior; the mod is not a
  mandatory dependency. Explicitly record whether validation uses a mod or
  engine-side composition. Oblivion Remastered is outside scope.
- Resolve city/parent worldspace alignment from records and explicit profile
  policy. Preserve source worldspace/cell/reference identities while composing
  their presentation and residency in one continuous coordinate space.
- Reconcile overlapping parent/child terrain, water, city proxy geometry,
  duplicated placements and gate collision. Preserve distinct authored objects;
  report intentional suppressions with source identities and reasons.
- Provide an open, traversable gate aperture. Any retained gate animation must
  agree with collision; crossing must not invoke the original city teleport.
- Stream required city meshes, textures and collision before they are visible or
  traversable. Use full-detail source building meshes near the gate and along
  the route; no required building may remain a low-detail proxy or fallback.
- Use the existing explicit imported-scene Vulkan path. Preserve cooked-scene
  and streamed-chunk compatibility unless a real layout change is required.
- Preserve building-interior doors and destination identities. Full quests,
  authored NPC schedules and compatibility with all city mods are follow-up work;
  do not silently remap scripts or persistent references to different objects.

## Definition of Done

1. **Continuous presentation:** From a pinned harbor approach, the player sees
   full-detail city architecture through the gate and walks into the streets
   and back out with continuous camera, lighting, terrain and water. No loading
   screen, teleport, scene reset, duplicate buildings or persistent holes occur.
2. **Physical traversal:** Normal player movement crosses the gate in both
   directions with supporting collision. No invisible gate barrier, floor gap,
   fall-through or penetration blocks the route. Nearby actors retain stable
   identities and supporting collision while the boundary streams.
3. **Composition correctness:** Required landmarks appear exactly once in the
   correct alignment. Required assets resolve without fallback. Source ownership,
   placement transforms and overlap/suppression decisions are auditable.
4. **Residency and state:** Leaving far enough to evict route cells and returning
   restores city and harbor geometry/collision without stale resources or
   duplicated references. Modified persistent reference state survives reload.
5. **Verification:** All required checks below pass with reproducible evidence.
   Track incomplete work as Partial; do not infer completion from static captures.

## Required Verification

- Add synthetic composition/streaming tests covering parent/child alignment,
  overlapping terrain/water, duplicate versus distinct placements, source
  identity preservation, gate transition suppression, retained interior doors,
  collision residency and persistent state after eviction/re-entry.
- Use owning local AGENTS.md and `tools/ai/nav.py tests <file>` to select focused
  importer, runtime, collision, residency and renderer checks. Run the optimized
  CTest suite and applicable sanitizer checks before marking Implemented.
- Run a pinned installed-content asset/assembly audit over both sides of the
  gate. Require zero unresolved required references, meshes or textures and
  document every composition exclusion. Independently review landmark alignment
  and full-detail building appearance against source content or reference views.
- Record a normal-input harbor → gate → city streets → harbor traversal, plus
  departure and identified-cell eviction/re-entry, with Vulkan validation.
  A fly-camera tour supplements but does not replace physical traversal evidence.
- Capture harbor approach, the open gate with buildings visible beyond it, the
  crossing and an interior street looking back toward the harbor. Log actual
  worldspace/cell identities, residency, collision readiness and failures.
- Measure optimized frame timing and publication/upload costs along the route
  against the project's current streaming budgets; record the applicable budget
  and results rather than inventing a new threshold for this ticket.
- Pin revision/dirty-diff identity, content hashes, composition/profile policy,
  commands, route/poses, time/weather, GPU/driver, framebuffer/internal extent and
  local evidence paths. Keep game/mod assets and captures local; commit only
  synthetic fixtures, reusable procedures and sanitized summaries.

Update `docs/PARITY.md` only after the acceptance gate passes, or record Partial
with the remaining criteria when an implementation slice lands.

## Implementation slice — 2026-10-09

The Anvil harbor showcase selects the explicit engine-side composition policy.
Paired city teleport doors and the parent city proxy are suppressed; baked gate
surfaces are excluded and sealing wall faces receive a bounded aperture before
render/collision generation. Composed source-cell identities are logged for
residency and eviction, and persistent exterior references participate in the
resident-cell check. Interior door policy is preserved.

The user-requested presentation flight enters the main gate, views the cathedral,
and leaves through the western waterfront gate to the docks. The supplemental
flight adds departure and re-entry. Synthetic checks and all 70 optimized CTest
targets pass; focused aperture ASan/UBSan checks pass with LSan disabled due to
sandbox tracing. Required physical and independent acceptance remains open.
See [verification and reproduction](../../validation/WORLD-004-open-anvil.md).
