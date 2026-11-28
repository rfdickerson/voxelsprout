# PERF-004: Long-Distance Terrain LOD and Tamriel Rebuilt Data

Status: Partial

Priority: P1

## Implementation progress

The geometry-only `morrowind_terrain_lod.h` reducer supports power-of-two
cell strides, preserves every source perimeter post for mixed-level boundaries,
and reports maximum vertical error at original height posts. Output references
source posts so subsequent material generation can retain LAND attributes;
it performs no I/O and does not alter collision inputs. This is a cell-level
foundation, not the multiresolution hierarchy or a runtime rendering feature.
Adjacent source LAND edges must agree; inconsistent authored heights still need
an explicit reconciliation policy.

A worker-callable per-cell hierarchy now prepares all seven reduction levels.
Pure selection uses a height-error/focal-length/depth projected-error estimate,
with coarsening headroom and immediate refinement at the configured metric limit.
Selection checks all levels because triangulation error need not be monotonic.
Invalid camera parameters select full detail; absent LAND produces no hierarchy.
This is not a spatial hierarchy or runtime visibility policy. Camera pitch/depth
effects, silhouette error and runtime captures remain required before the metric
can establish the ticket's bounded projected-error acceptance criterion.

`odai_morrowind_terrain_lod_tests` passes in RelWithDebInfo, covering all supported
strides, decreasing triangle counts, planar error, discarded peaks, complete
cell area, manifold interior edges, full perimeter segmentation, negative-cell
placement, deterministic output, hierarchy equivalence, selection thresholds,
hysteresis, nonmonotonic error and invalid input. Runtime selection, materials,
profile/cache identity, worker streaming, bounded residency,
near/far motion captures and reference performance verification remain pending.

The pinned TR 25.08.12 / Tamriel Data 25.05 inventory audit passes with and
without TR_Factions: all 3,898 winning height surfaces (2,592 from TR_Mainland)
generate seven geometry levels and stride-two terrain materials with zero
failures. Exact source-record coordinate sets match the importer inventory.
Twenty cells have no LAND; twelve legitimate texture/color-only LAND records
declare no heights and produce no terrain. Synthetic regressions reject missing
materials, malformed winning heights and empty coverage. See
[the coverage report](../../validation/PERF-004-terrain-coverage.md).
Cross-cell seams, visual/material appearance and runtime coverage remain pending.

The [visual check report](../../validation/PERF-004-visual-checks.md) records
failed 8/16-cell mainland preview cooks: winning source LAND edges disagree by
up to 160 units around Old Ebonheart and 4,408 around Akamora. A smaller matching
edge region has diagnostic native-DPI approach/retreat and full-detail control
captures, with no obvious persistent crack in sampled frames. This does not
establish long-range visual acceptance; the edge policy, runtime handoff and
32-cell path remain required.

## Goal

Render a continuous distant landscape beyond the playable cell ring, using
terrain levels of detail whose preparation, publication and memory cost remain
bounded during travel. Support Tamriel Rebuilt and Tamriel Data as first-class
TES3 content through the normal content profile, importer and imported-scene
renderer. Mainland geography must work because its winning records and assets
are supported, without a separate mainland rendering path or hard-coded region
list.

The initial long-distance reference target is a configurable **32 exterior-cell
radius** around the camera for TES3 terrain, with nearer 8- and 16-cell settings
also verified. These are planned visibility targets, not measured performance
claims. Larger ranges may be configured with corresponding finite budgets; 32
cells is the initial verification range, not a hard-coded geographic limit.
Fog may blend the outer boundary but must not conceal missing terrain
within the selected visible range. Near playable terrain retains its current
geometry, material quality and collision contract.

## Dependencies and existing architecture

- RENDER-TERRAIN-001/002 and RENDER-TEX-001: TES3 LAND heights, normals,
  vertex colors, LTEX material resolution and terrain blending.
- [WORLD-003](../world/WORLD-003-cell-streaming.md), PHYS-001/002: playable
  residency, persistent state and terrain collision.
- [MOD-TES3-001](../modding/MOD-TES3-001-tamriel-rebuilt.md): pinned mainland
  content profiles, master chains, overrides and asset provenance. This ticket
  does not certify mainland quests or complete that capability.
- [PERF-002](PERF-002-multithreaded-game-updates.md) and
  [PERF-003](PERF-003-budgeted-foreground-publication.md): worker preparation,
  shared foreground allowance, cancellation, upload and backlog limits.
- HARNESS-004/005: visual comparisons, reproducible routes, attribution and
  reference-host regression enforcement. PERF-001 frame-time gates remain
  independently applicable.

Inspect the owning local guides before implementation. Start with
`src/import/bethesda/{morrowind_terrain,land_lod,content_profile,cell_streamer}`,
the application LOD integration and renderer chunk uploads. Existing authored
Oblivion/Fallout/Skyrim LOD support is useful infrastructure; it does not establish
generated TES3 terrain LOD or mainland coverage. Preserve those paths and the
single imported-scene renderer. Reuse explicit tile/chunk control flow and the
existing job system, without a generalized scheduler or render graph.

## Required behavior

### Terrain coverage and quality

1. Derive a multiresolution terrain hierarchy from the active winning TES3 LAND
   records. Select tiles by camera distance and projected error, with a finite
   visible footprint, deterministic selection and transition hysteresis.
   Coarsening must reduce triangle and preparation costs rather than retaining
   full-resolution cells throughout the distant footprint.
2. Handle negative coordinates, sparse occupied cells, disconnected landmasses,
   plugin-expanded bounds and adjacent cells contributed by different masters.
   Missing LAND is distinct from failed extraction; neither becomes invented
   land connecting islands or filling the sea. Preserve authored coastlines,
   height scale and placement.
3. Keep adjacent tile edges and near/distant handoffs continuous across different
   LOD levels. Motion captures must show no persistent cracks, exposed holes,
   z-fighting or double geometry. Use an explicit edge/transition policy; lowering
   the whole distant surface is not sufficient acceptance evidence.
4. Preserve the appearance of winning terrain textures, normals and vertex colors
   at reduced detail. Any baked or downsampled material must retain layer/provider
   identity and avoid seams at plugin boundaries. Keep distant land and water
   placement consistent with the near landscape.
5. Distant visual tiles do not announce playable residency or replace near
   collision. Approaching a distant tile uses the existing safe activation rule;
   full-detail terrain, collision and gameplay must be ready before normal entry.
   Interior/worldspace transitions must not display tiles from the previous space.

### First-class Tamriel Rebuilt data

6. Resolve the selected installed release through ordinary content profiles,
   including its declared Tamriel Data/mainland master and archive dependencies,
   optional faction integration and user-selected overrides. Missing required
   masters, assets or incompatible content produce specific diagnostics.
7. Enumerate terrain coverage from every occupied winning LAND cell in the active
   profile, including released mainland cells and overrides to base-game land.
   Do not assume vanilla Vvardenfell bounds, vanilla texture indexes, fixed BSA
   names, engine-specific mod installation paths or a fixed release cell count.
   Optional preview plugins contribute only when explicitly selected.
8. Profile changes, winning LAND/LTEX overrides and provider changes invalidate
   derived tiles correctly. Tile identity includes game/space, coordinates, LOD
   level, content fingerprint and derivation version. Cache validation must reject
   another profile's or generation's tiles. Existing cooked scenes and saves
   remain compatible; any new derived LOD cache is independently versioned.

### Worker streaming and bounded resource use

9. Read source data, decompress archives, generate reduced meshes/materials and
   write derived caches on workers. Use independent archive reads and bounded
   request batches; measure NVMe service time separately from decompression,
   generation and OS page-cache hits. Reuse immutable decoded inputs where safe.
   Do not join workers or perform synchronous disk/decode work in routine frames.
10. Stage tiles privately, publish through renderer-owned continuations and charge
    all foreground work to the PERF-003 allowance. Cancel obsolete camera/profile/
    worldspace generations safely and retain the last valid visual coverage while
    replacement tiles prepare. Prioritize approaching terrain with deterministic
    aging and reserved retirement progress.
11. Bound CPU source/decoded/derived bytes, upload/staging/GPU bytes and queued tile
    counts independently of the total mainland area. Apply producer backpressure,
    coalesce obsolete requests and release evicted data safely. Repeated travel
    over the same corridor must settle to a stable working set rather than retain
    every visited cell. Export saturation, pending age and deferral reasons.

## Verification and acceptance

- Game-data-free fixtures cover height reduction, material/provider overrides,
  negative coordinates, sparse islands, cross-master boundaries, adjacent mixed
  LOD levels and near/distant handoff. Assert stable tile identities, matching
  shared edges, bounded projected error and unchanged near collision queries.
- Fake-clock/byte tests cover shared publication allowance, finite queue/memory
  caps, priority aging, retirement progress and cancellation at every stage.
  Vary worker completion order; settled results must be identical. Teleport,
  profile replacement and eviction/revisit must not publish stale tiles.
- Pin a locally installed released Tamriel Rebuilt + Tamriel Data profile and
  derive its terrain inventory from winning records. Audit the full occupied-cell
  set for derivation/material failures. Use representative routes for coast/sea,
  mountain horizon, mainland/base-game boundaries and dense mainland settlements;
  include optional-profile/override comparisons. Keep retail data and derived
  assets local.
- Capture matching stationary poses and continuous approach/retreat routes at
  8-, 16- and 32-cell ranges. Review near/far transitions for seams, holes,
  flicker, lost coastline detail and incorrect materials. Exercise arrival,
  eviction and revisit through ordinary traversal as well as fly-camera probes.
- Run three optimized native-1920x1080 balanced/TAA repetitions for the pinned
  32-cell reference route, plus matched near-only controls. Preserve raw outliers
  and arrival/retirement work. Verify actual presentation settings and report
  frame CPU/GPU distributions, publication slices, I/O/decode/generation latency,
  tile counts, triangles, memory, upload bytes, cache state and oldest pending age.
  Warm-cache and cold-storage diagnostics must remain separate.
- Before acceptance, commit versioned route/budget metadata with finite visibility,
  projected-error, memory, byte, queue and latency limits derived from capacity and
  approach speed. Meet PERF-003's unchanged 1 ms allowance, 0.25 ms slice target
  and <=1.25 ms routine-frame gate, and the selected PERF-001 frame-time gate.
  Increasing view distance must not silently lower native quality or weaken gates.
- Run focused importer/renderer/residency tests, full optimized CTest, reporter
  rejection tests and Vulkan validation. Preserve shared-path synthetic support
  for all five games. Enforce intentional time/byte/backlog and stale-tile failures
  in CI/reference-host checks; no test passes by deferring all terrain forever.

## Definition of Done

The 32-cell reference target, full pinned mainland terrain inventory, visual
handoff checks, bounded worker/resource behavior and three-run performance gates
pass, with automated regression enforcement and retained raw evidence. Tamriel
Rebuilt works through the normal profile and winning-record pipeline. Update
`docs/PARITY.md` only after verification; retain Planned or Partial while required
coverage, quality or performance checks remain incomplete.
