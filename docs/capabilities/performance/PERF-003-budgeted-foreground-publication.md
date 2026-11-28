# PERF-003: Budgeted Foreground Publication

Status: Partial

Priority: P0 — remaining streaming-tail work supporting PERF-001 and PERF-002.

## Problem and goal

Worker preparation does not bound the cost of making its results live. A cell,
actor template, or eviction can still trigger enough owning-thread work to miss
a frame deadline. Several individually bounded subsystems can also spend their
budgets in the same frame and exceed the total available time.

`CellStreamer::applyCompletedLoads` currently checks elapsed time between cells
and always permits one whole cell. Renderer chunk addition and resident callbacks
therefore remain indivisible at that boundary. Existing worker preparation and
incremental actor uploads are useful foundations, but do not establish one shared
foreground publication budget.

The latest guard-free PERF-001 streaming controls at 60% scene scale have GPU
median 6.02–6.07 ms and p95 7.31–7.47 ms, while two of three runs still have wall
interval p99 near 10.9 ms. This motivates investigating foreground tails; it does
not prove publication accounts for every outlier. Native 1080p GPU median remains
about 10.24 ms and requires separate throughput work.

Provide resumable publication and retirement with a shared per-frame budget,
bounded pending memory, and correct world activation. A large item must progress
over multiple frames without a whole-item exception to the budget.

## Dependencies and scope

- [PERF-001](PERF-001-120hz-frame-pacing.md): 90 Hz milestone frame-time acceptance; publication slice limits remain unchanged.
- [PERF-002](PERF-002-multithreaded-game-updates.md): worker preparation,
  deterministic ownership and CPU gates. This ticket owns the shared publication
  budget and continuation contract; completing it does not complete PERF-002.
- [HARNESS-005](../harness/HARNESS-005-performance-scenarios.md): frame attribution,
  reproducible routes and reference-host regression reporting.
- [WORLD-003](../world/WORLD-003-cell-streaming.md), PHYS-001 and PHYS-002:
  residency, persistent state, static collision and terrain collision contracts.

Cover the existing Bethesda imported-scene path: cell and actor publication,
geometry/texture upload preparation on the owning thread, gameplay registration,
collision/navigation activation, eviction and resource retirement. Reuse prepared
payloads and existing continuation paths. Keep Vulkan mutation renderer-owned.

Do not introduce a generalized scheduler/render graph, another rendering path,
new serialized scene layouts, or a separate game-specific publication pipeline.
Frame-start pacing, presentation-feedback implementation and native GPU shading
optimization are separate work. MAILBOX with three GPU slots and sufficient
swapchain images remains the reference presentation configuration.

## Required behavior

### Shared budget and bounded steps

1. Create one foreground publication allowance per engine frame. All participating
   tick and render stages consume it; moving work between stages must not reset
   the allowance. Include queue handling, callbacks, allocation, cancellation and
   retirement bookkeeping in its accounting.
2. Use a monotonic elapsed-time allowance together with explicit work/byte limits.
   Account only publication slices, not unrelated rendering between slices.
   Stop admitting work when the shared allowance is exhausted. Do not borrow
   future-frame allowance or force one whole cell/template through for progress.
3. Represent expensive operations as explicit resumable stages with stable cursors.
   Split oversized geometry and texture payloads, registration batches and cleanup.
   An indivisible driver call is not preemptible: record its overrun, and reduce
   its inputs or prepare capacity earlier where possible. Never silently exempt it.
4. Keep disk I/O, decoding, large CPU transformations and safe CPU destruction on
   workers. Avoid foreground worker joins, device/queue idle waits and waiting for
   upload completion. Poll readiness and continue on later frames. GPU retirement
   still respects actual submission completion and existing lifetime rules.
5. Bound GPU upload bytes independently of CPU time. Fast enqueueing must not
   produce an unbounded transfer burst or pending GPU allocation backlog.

### Correctness, progress and backpressure

6. Stage results privately until their required dependencies are ready. Define
   distinct prepared, uploading, activation-ready and resident states; do not
   announce playable residency before required collision, terrain and gameplay
   state exist. Render proxies or the last valid state may remain meanwhile.
   Empty geometry cells must still publish their gameplay and collision state.
7. Tag continuations with world/cell/object identity and generation. Reject stale
   work after eviction, teleport, save/load or worldspace changes. Cancellation
   at every stage releases partial resources safely without a synchronous cleanup
   spike. Persistent state and stable object identity survive eviction/revisit.
8. Prioritize approaching playable cells, then other visible work, with explicit
   aging and reserved retirement progress. Use stable tie-breaking and preserve
   gameplay commit order across different worker completion orders. Define a
   loading-boundary rule when critical work is late; never allow entry into absent
   collision or hide a synchronous emergency publication inside a normal frame.
9. Cap pending CPU bytes, staging/GPU bytes and continuation counts. Apply producer
   backpressure before those caps are exceeded; coalesce superseded requests.
   Eligible work and retirement must make progress under sustained admissible load.
   Overload must be reported rather than concealed by unbounded queues or starvation.

## Budget and telemetry contract

Initial reference target: **1.0 ms total foreground publication allowance per
frame**, with **0.25 ms maximum individual slice**. Because slices are cooperative,
the measured total must remain **<= 1.25 ms per routine frame** on the reference
host. These are proposed implementation acceptance targets, not existing results
or a hard real-time OS guarantee. Budget overruns, including driver/scheduling
outliers, remain in raw measurements and fail this reference gate.

Before acceptance, version the upload-byte, pending-memory, queue-count and
publication-latency limits for the reference route in its budget metadata. Choose
them from measured capacity and approach speed; do not invent universal byte
limits or calibrate them upward merely to accept a failing run. Test the limits
independently from wall-clock measurements using a controllable clock.

Record per frame: allowance, consumed time, largest slice and stage, overrun,
uploaded bytes, queued/retired bytes and items, oldest pending age, deferral reason,
activation latency, stale/cancelled results and loading-boundary delays. Include
work across tick and render with frame/submission attribution where applicable.
Use bounded event storage; avoid synchronous per-item logging in acceptance runs.
Export missing data explicitly and reject incomplete gate inputs.

## Implementation work packages

1. Map existing cell/actor continuation and retirement paths, and attribute the
   current worst frames before changing scheduling. Read each owning local guide.
2. Add the small shared allowance/accounting contract and deterministic tests.
3. Make cell renderer upload and resident callbacks resumable; integrate existing
   actor upload continuations into the same allowance.
4. Add staged activation, generation checks, bounded cancellation/retirement and
   producer backpressure. Verify boundary and persistence behavior.
5. Extend HARNESS-005 telemetry and rejection tests, then run matched optimized
   controls and record acceptance evidence.

Primary interfaces to inspect: `src/import/bethesda/cell_streamer.cc`,
`src/games/bethesda/bethesda_app.{h,cc}`, `bethesda_actors.{h,cc}` in the same
directory, renderer chunk/skinning upload paths, and the Bethesda gameplay,
collision and navigation publication callbacks. Keep orchestration in the
application/import integration and GPU ownership in the renderer.

## Verification and acceptance

- Synthetic oversized cells and actor payloads require multiple frames. Concurrent
  cell, actor and retirement work shares one allowance, including callbacks and
  empty cells. An injected expensive slice is detected as an overrun.
- Fake-clock tests cover exact exhaustion, bounded slice overshoot, resumptions,
  byte limits, queue/memory caps, priority aging and retirement progress. No test
  may pass merely because all work was deferred forever.
- Cancel or fail each stage; exercise teleport, door/worldspace transitions,
  save/load and eviction/revisit. Check no stale activation, leaked partial GPU
  resources, missing playable collision or changed persistent state. Vary worker
  completion order and compare outcomes at equivalent logical activation points.
- Run three optimized streaming Balmora repetitions with matched route, caches,
  build, power policy, sustained conditioning, quality and presentation settings.
  Verify actual MAILBOX, three GPU slots and image count. Keep preloaded controls
  separate. Retain raw outliers and all post-warmup arrival/retirement work.
- Every repetition must satisfy the publication time, byte, backlog and latency
  limits, with zero unsafe boundary crossings and no routine loading-boundary
  interruption. Report PERF-001 distributions unchanged alongside publication
  results; demonstrate reduced publication tails against matched controls without
  increasing missing content, backlog or GPU upload stalls.
- Run focused ownership-mapped tests, full optimized CTest, reporter tests and
  Vulkan validation for continuation, interruption and deferred release. Exercise
  shared-path synthetic fixtures for all five supported games; retail data and
  real-scene captures stay local.
- Enforce synthetic regressions on ordinary CI and the measured publication gate
  on the fixed reference host. Intentional time/byte/backlog violations must fail.

## Definition of Done

All required behavior, synthetic correctness checks and three-run reference
publication gates pass; finite byte/memory/latency limits and raw evidence are
recorded; automated regression enforcement is active. Update `docs/PARITY.md`
only after verification. Otherwise retain Planned or Partial and list omissions.

PERF-001 remains independently gated by full frame-time distributions, native
quality requirements and displayed cadence. Finishing this ticket does not waive
those requirements or certify 120 Hz by itself.


## First implementation increment — 2026-10-05

The engine loop now owns one 1 ms allowance spanning tick and render. Scoped
publication accounts only its own elapsed work and records the largest stage,
0.25 ms slice overruns and admission deferrals without clamping measurements.
The clock is injectable for deterministic tests. Initial loading outside the
frame loop retains the existing unbudgeted path.

Normal streamed cell application, per-cell eviction, actor texture continuation,
actor mesh installation and player-avatar upload consume this allowance. Eviction
runs before new cell application so arrivals cannot continually displace resource
release. Actor textures examine at most one entry per foreground call, including
cache hits; their cursor and acquired references survive deferral. Mesh remapping
and installation require a separate admission after texture publication finishes.
This can extend actor readiness latency and needs measured latency limits before
acceptance. Existing per-call actor byte policy, including its oversized-texture
exception, remains; it is not yet a strict shared byte limit.

CSV schema 3 has an optional `publication_version=1` extension. It exports
allowance, slice limit, consumed time, largest slice/stage, slice count, deferrals
and slice overruns. The reporter retains distributions and originating-frame
outliers, rejects incomplete/non-finite extension data and explicitly labels
`complete_coverage=false`. Older evidence has unavailable publication data, not
zero cost. This extension is diagnostic; there is no full PERF-003 gate yet.

Saved pre-change guard-free traces show 9.14–10.64 ms cell application in the
largest tick outliers: renderer upload is 3.38–7.66 ms and gameplay upsert
1.87–3.24 ms in the inspected frames. Source evidence is the enabled streaming
runs under `/tmp/perf001-fine-culling-no-guards-20261005/`. These establish the
priority for subsequent continuations, not a before/after performance claim.

Verification so far: 66/66 optimized CTest tests, 30/30 Python reporter tests and
standalone Vulkan smoke with Khronos validation pass. New cases cover shared
allowance exhaustion, exact boundaries, untruncated overshoot, unrelated-time
exclusion, fresh-frame reset, CSV attribution/missing data, and cache-hit texture
continuation with interruption/replacement. Logs remain local under
`/tmp/perf003-{ctest,vulkan,build}.log`.

Remaining work: whole-cell renderer upload and resident callbacks are still
indivisible and may exceed both timing targets. Actor mesh/avatar upload and
individual textures can likewise overrun. Actor residency refresh, broad-phase,
LOD publication, transition/loading work and renderer-internal retirement are
not fully covered. Resumable staging/activation, generation-aware cancellation,
strict shared upload-byte limits, pending memory/queue caps, priority aging,
loading-boundary rules, publication latency gates and reference-host enforcement
remain open. No full three-run acceptance or native-quality/display-cadence
claim is made. PERF-001 and PERF-002 retain their existing requirements.


A single optimized integration diagnostic retained 1200 attributed streaming
frames at 1920x1080 output, scale 0.6 and reflection divisor 4. Actual presentation
was MAILBOX with five images and three GPU slots, with completion waits disabled.
GPU coverage was 100%, with zero skipped submissions or rejected presents. The
publication extension recorded 30 frames above the 1 ms allowance, publication
p99 7.013 ms and maximum 15.607 ms; the three largest publication slices were
whole-cell work. Wall interval median/p95/p99/max were
6.353/8.199/14.448/27.020 ms, including seven intervals above 16.67 ms. Both
publication and PERF-001 acceptance therefore fail.

This run retained balanced power policy and is not a matched comparison against
the earlier performance-policy controls. It verifies integration and exposes the
remaining oversized steps, not a performance improvement. Raw CSV, report,
binary fingerprint and runtime log remain in `/tmp/perf003-streaming-diagnostic/`;
final optimized build log is `/tmp/perf003-build-final.log`. The full three-run,
conditioned reference-host acceptance remains outstanding.


## Streamed renderer continuation — 2026-10-05

The existing imported-scene upload routine now supports an owning-thread
continuation. Streaming processes one texture, 2048 vertices, 32 source draws,
or 256 KiB of geometry transfer per step. Startup and explicit synchronous
uploads drive the same routine to completion. These item limits bound loop work;
they do not establish the 0.25 ms slice target or a shared upload-byte gate.
Arena allocation/growth, final draw/GI publication and resident callbacks remain
indivisible. Transfers complete before the chunk becomes live; gameplay/collision
callbacks finish before the residency planner reports the cell resident.
Renderer visibility can precede callback completion, so fully staged activation
is still outstanding.

Only one cell continuation is active. Publication follows request order rather
than worker completion order, and each step rechecks current residency eligibility.
Cancellation unwinds private texture/material/arena ownership on the renderer
thread. CPU payload destruction after ordinary retirement moves to a worker.
Scene replacement increments a renderer generation; stale continuations fail and
their guards cannot free replacement resources in recycled slots. Completed
continuations retain their own chunk index across later uploads and repeated
polls. This remains explicit imported-scene control flow, with no new scheduler
or serialized layout.

Verification: the final optimized build, 66/66 CTest and 30/30 reporter tests pass.
Standalone Vulkan smoke with Khronos validation passes with no VUIDs, including
multi-step completion/cancellation fixtures for all five games, replacement while
private arena ranges are allocated, and repeated polling after another upload.
Logs: `/tmp/perf001-resume-{build,ctest,vulkan}.log`.

Three fresh 1200-frame streaming diagnostics use native 1920x1080 output, scene
scale 0.6, reflection divisor 4, MAILBOX, five images, three GPU slots and disabled
present completion. All have full GPU attribution, zero skipped submissions and
zero rejected presents. AC/balanced policy is retained; there is no sustained
performance-policy conditioning or matched before/after control, so these are
integration diagnostics rather than reference acceptance or improvement evidence.

| Run | Interval median ms | p95 ms | p99 ms | Max ms | Stddev ms | >16.67 ms | Publication p99 ms | Publication max ms | Frames >1 ms allowance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7.302 | 10.165 | 11.584 | 28.421 | 1.845 | 1 | 3.605 | 23.632 | 48 |
| 1 | 7.412 | 10.109 | 11.442 | 16.095 | 1.778 | 0 | 3.531 | 6.758 | 58 |
| 2 | 7.550 | 10.162 | 11.474 | 15.421 | 1.759 | 0 | 4.067 | 6.795 | 63 |

All three fail PERF-001 p95/p99/jitter and the publication target. Every run has
15 frames whose largest slice is cell activation, all above 0.25 ms; maximum
activation slices are 5.27/6.00/6.20 ms. Run 0 also retains a 22.71 ms geometry
slice, whose internal cause is not isolated by this telemetry. Actor mesh slices
reach 1.87/1.21/1.50 ms. Largest-stage telemetry identifies only the largest slice
in each frame, not a complete per-stage cost distribution. Next priorities are
resumable gameplay/collision activation and actor mesh installation, with arena
growth and final publication separately investigated. Pending-memory/latency caps,
byte enforcement, safe loading boundaries and fixed-host gates remain required.
Raw CSV, logs, reports, captures and binary fingerprint remain local under
`/tmp/perf001-resume-streaming/`. PERF-003 remains Partial.


The subsequent activation investigation adds versioned schedule/residency/door
attribution and replaces per-reservation 1440-minute scans with equivalent interval
checks. Three matched pairs reduce schedule resolve maxima from 2.23–2.38 ms to
0.48–0.54 ms and callback peaks from 5.23–6.01 ms to 4.23–4.41 ms. Complete frame
pacing still fails p95, and callbacks remain indivisible and over budget. See
[PERF-001](PERF-001-120hz-frame-pacing.md#cell-activation-telemetry-and-schedule-overlap-optimization-2026-10-05)
for controls, limitations and verification. PERF-003 remains Partial.


## Activation cost reduction — 2026-10-06

Present-ID correlation identifies CPU publication as a contributor to some missed
refreshes even when frame starts stay near 16.7 ms. The largest activation costs
are lightweight collision bucket construction and copying/sorting the complete
actor/anchor catalog during schedule publication.

The existing worker-prepared cell payload now contains private CollisionWorld
buckets. Publication consumes the prepared result on the owning thread rather
than building triangle normals and spatial buckets there. Preparation/discard
has no residency side effects; planner residency still commits after callbacks.
The snapshot includes both enabled and disabled collision references. Enable/
disable changes while preparation is in flight, or a foreground scene override,
reject the new prepared buckets and retain current-state synchronous collision.
Those exceptional rebuilds remain accounted and can overrun; they are not hard
bounded. Cells outside the existing prepared-payload path retain their previous
synchronous API. Cooked scenes and save formats are unchanged.

Schedule compilation now sorts/deduplicates pointers to immutable cell actors
and anchors instead of copying their strings, tags, relationships and packages.
Only a small faction-membership vector is copied/sorted per actor, preserving
logarithmic membership lookup without mutating cell payloads. Outputs own their
records; no borrowed pointers escape compilation. Existing schedule ordering,
reservation/selection rules and synchronous publication are preserved.

Three interleaved old/new optimized pairs use native 1920x1080 windowed
balanced/TAA, actors-enabled Balmora streaming, Wayland MAILBOX, seven images,
three GPU slots and present-feedback pacing with a 90 FPS ceiling (effective
60 FPS on fixed 120 Hz/VRR off). Each has 240 warmup and 1200 measured frames.
Validation and completion waits are off. Settled AC/performance policy is
restored to balanced afterward. Every run activates 15 cells and 1769 instances
in its measured window and has all 1200 complete present timing reports.

| Pair | Callback max before / after ms | Collision max before / after ms | Schedule gather max before / after ms | Frames >1.25 ms total publication before / after |
| --- | ---: | ---: | ---: | ---: |
| 0 | 3.826 / 1.302 | 1.516 / 0.007 | 1.472 / 0.122 | 15 / 13 |
| 1 | 2.943 / 1.351 | 1.644 / 0.006 | 0.864 / 0.146 | 20 / 7 |
| 2 | 3.447 / 1.188 | 1.610 / 0.005 | 0.978 / 0.120 | 32 / 7 |

Total publication maxima after the change are 2.263/2.180/2.055 ms; callback
slices are admitted after other work has already consumed part of the allowance.
All three still fail the <=1.25 ms routine-frame publication target and the
0.25 ms slice target. Before pair 1 retains a 44.272 ms publication outlier;
that is not its activation callback maximum and is not attributed to this fix.
No raw outliers are excluded.

Prepared buckets add transient CPU data to pending cell payloads; strict pending-
byte limits are still required. Observed peak RSS is 1275–1276 MiB before and
1266–1287 MiB after, without establishing a memory acceptance gate.

Three-refresh gaps between usable first-pixel samples fall from 79 to 49 across
the matched captures, but first-pixel p99 remains about 25 ms in every run. Long
sample gaps spanning unavailable timestamps remain ambiguous. This is reduced
activation cost, not a physical jitter pass or a PERF-001 recalibration.

Verification: 66 optimized CTest targets and 48 reporter tests pass; strengthened
schedule tests additionally check faction preference over a closer unfactioned
anchor, unchanged inputs and reordered/duplicate catalogs. Prepared-collision
tests cover worker ownership, hidden floors, enable/disable invalidation, moved
handles, replacement, eviction, empty cells and oversized cancellation. A native
streaming validation run of both changes has no reported Vulkan validation errors.
Evidence remains local in `/tmp/cell-activation-final-controls/` (raw CSVs, logs,
binary fingerprints, power snapshots, `activation-summary.json` and
`jitter-summary.json`) and `/tmp/cell-activation-final-validation/`. The earlier
collision-only series is in `/tmp/cell-activation-controls/`.

PERF-003 remains **Partial**. Runtime-object registration and global schedule
resolution still execute within whole-cell callbacks. Explicit resumable private
activation/commit, exceptional rebuild handling, strict byte/backlog/latency
limits and reference-host gate enforcement remain required; reducing allocations
does not establish a bound for arbitrarily large cells or catalogs.


## Deferred gameplay activation — 2026-10-06

`CellStreamer` now has a private activation-preparation prerequisite after upload
readiness. A false readiness result stops publication for that frame; neither
resident callbacks nor planner residency advance. Empty geometry cells use the
same prerequisite. Cancellation continues to use the existing planner check and
worker retirement before any callback runs. Enqueue and readiness-poll time remain
inside the existing CellActivation slice and callback telemetry.

For streamed Morrowind gameplay payloads, the prerequisite takes a constant-cost
shared immutable catalog snapshot and queues schedule compilation plus actor,
anchor and physics-policy index construction on the existing cell job system.
The worker owns its inputs and never accesses the session or live world. Only
one catalog preparation belongs to the active ordered cell. A catalog reset,
replacement or changed upsert gives the catalog a new identity; a stale prepared
result is retired on a worker and preparation restarts from the current snapshot.
Unchanged upserts preserve identity. Synchronous catalog mutation uses copy on
write while a snapshot is pinned.

The final callback validates session content/version and catalog identity, then
swaps complete catalog, schedule and index buffers. Old buffers are retained by
the consumed result and released on workers. Existing game clock, residency,
stimuli and actor state stay live throughout preparation. Runtime objects and
local scripts still become live together with the final collision/gameplay
callback. Startup, missing prepared payloads and explicit zero-worker operation
retain the measured synchronous path.

Foreground schedule gather/resolve/index statistics are zero for a prepared
publication: its compilation was performed on a worker. This is not a claim that
compilation is free or that the entire activation callback is bounded. Runtime
object/script registration, anchor materialization, collision/navigation commit
and residency updates still require foreground work. The temporary catalog copy
and rebuilt indexes also need inclusion in strict pending-byte enforcement;
existing outstanding-cell limits do not establish that gate.

Regression coverage compares prepared publication with synchronous compilation
and subsequent deterministic gameplay behavior, including duplicate-key
precedence, replacement, private state before publication, consumed-result
rejection, pinned snapshot immutability, changed upserts, resets, identical catalog
reinstallation, empty cells and session fingerprint rejection.


Matched native evidence is in `/tmp/activation-callback-controls/`, with three
interleaved before/after pairs, 240 warmup plus 1200 measured frames per run,
native 1920x1080 balanced TAA, streamed Balmora actors, MAILBOX with seven images
and three GPU slots, Wayland present timing/pacing, and completion/validation off.
The 90 FPS ceiling locks to an effective 60 FPS on the fixed 120 Hz display.
Every run has 1200 complete timing reports, 100% feedback lock, and the same
15 activated cells / 1769 instances. Power policy settled before measurement and
was restored afterward. The before binary already contains the collision-bucket
and borrowed-schedule-input reductions above; this measures the additional
activation preparation change.

| Pair | Callback max, before → after (ms) | Gameplay upsert max, before → after (ms) | Frames over 1.25 ms, before → after | Total publication max, before → after (ms) |
| --- | --- | --- | --- | --- |
| 0 | 1.082 → 0.911 | 0.694 → 0.016 | 11 → 4 | 18.022 → 2.040 |
| 1 | 1.214 → 0.845 | 0.719 → 0.015 | 17 → 4 | 56.923 → 54.075 |
| 2 | 1.305 → 0.538 | 0.785 → 0.010 | 18 → 2 | 2.264 → 1.995 |

Over-budget frames total 46 → 10 across 3600 measured frames per binary. The
54–57 ms pair-1 spikes are attributed to `cell_geometry`, with zero activated
cells and zero callback work in those frames; they remain raw failures and are
not explained or fixed by gameplay preparation. Runtime object registration now
dominates the worst activation callbacks (after maxima 0.433–0.732 ms). The
0.25 ms callback slice target and 1.25 ms total gate still fail.

CPU interval p99 is 16.760–16.808 ms before and 16.781–16.798 ms after; GPU median
is 8.098–8.395 ms before and 8.202–8.286 ms after, with GPU p95 9.505–9.958 ms
before and 9.425–9.936 ms after. Native first-pixel interval p99 remains about
25 ms in all runs. These results do not demonstrate a physical jitter fix.
Zero first-pixel reports remain unavailable observations, so multi-refresh gaps
must retain the earlier attribution caveat.

Peak RSS increases from 1264–1284 MiB to 1289–1320 MiB (paired increases about
20–36 MiB). The private catalog/index copy is an explicit memory tradeoff; finite
pending-byte enforcement remains required before acceptance.

Verification: 66/66 optimized CTest targets and 48/48 reporter tests pass.
`/tmp/activation-callback-validation/` separately exercises the final native
streaming binary with Vulkan validation and present completion enabled, with no
VUID or validation errors. Full evidence also includes the build/test logs at
`/tmp/activation-callback-final-build.log`, `/tmp/activation-callback-ctest.log`
and `/tmp/activation-callback-reporter-tests.log`. Status remains Partial.

## Arena isolation and interruption safety — 2026-10-06

Incremental geometry publication now ends draw/water preparation before arena
allocation and ends arena preparation before the first geometry transfer. Arena
allocation/growth and range reservation have a distinct `cell_arena` slice in the
existing publication extension, accepted by the reporter. The 0.25 ms slice and
1 ms shared allowance are unchanged; arena driver calls remain indivisible and
their overruns are recorded. Earlier `cell_geometry` outliers cannot be attributed
retroactively to arena growth, and no new timing improvement is claimed.

Failed arena growth now retires private destination buffers after copies already
submitted before the failure. Scene replacement also retires shared geometry and
water buffers after both the last graphics submission and pending uploads, even
before the first frame. Neither correction adds an owning-thread wait.

Verification: optimized build, 66/66 CTest targets and 48/48 reporter tests pass.
An injected failure on the second arena-copy submission exercises partial-copy
retirement, unchanged old arenas, successful retry and immediate scene replacement.
The first fault-injection run exposed replacement lifetime VUID 00922; the corrected
final run has no VUIDs or validation errors. Cancellation now includes private arena
reservations for all five supported game tags. A fake-clock check preserves arena
overrun attribution. Final logs remain local at `/tmp/perf003-arena-build-verified.log`,
`/tmp/perf003-arena-ctest-verified.log`, `/tmp/perf003-arena-reporter-tests.log` and
`/tmp/perf003-arena-vulkan-verified.log`; the expected injected out-of-host-memory
submission error is present in the successful smoke log.

Status remains Partial. Object/script registration, actor mesh slicing, bounded
arena growth, strict shared byte/backlog/latency limits, full publication coverage
and three-run reference-host enforcement remain outstanding.

## Worker archive reads and repeated residency validation — 2026-10-06

POSIX BSA extraction now retains one immutable read handle per indexed archive
and uses independent positional reads, avoiding per-asset open/seek/close work
and a shared seek mutex. Copies share handle ownership; reopening one archive
does not invalidate another copy. Compressed payloads and their original-size
prefix are read in one request. Windows retains independent extraction streams.
Decoding remains local to each worker, with unchanged zlib and codec-selection
semantics. Archive/cooked-scene/save formats are unchanged.

LZ4 overlapping matches now seed a pattern and expand it with non-overlapping
copies rather than per-byte vector appends. Known nonzero declared output sizes
bound literal, match and stored-block expansion before allocation. Tests cover
short/extended patterns, oversized output, retained handles, rename/reopen,
truncated files and existing concurrent archive extraction.

Three interleaved old/new archive-service pairs read the same 2,000 sampled
mesh/texture entries per run. Each executable records one warmup and three
measured runs at one and four workers. Warm OS page-cache medians in milliseconds:

| Archive / codec | One worker before / after | Four workers before / after |
| --- | ---: | ---: |
| Morrowind, uncompressed | 27.206 / 13.706 | 6.666 / 3.439 |
| Skyrim SE meshes, LZ4 | 370.322 / 280.467 | 92.867 / 63.976 |
| Oblivion meshes, zlib | 860.111 / 835.643 | 210.836 / 210.209 |

These are warm extraction-service results, not cold NVMe throughput or an
end-to-end cell-latency improvement. The data resides on encrypted Btrfs on the
local Samsung NVMe device; balanced power policy was retained. All sampled byte
counts/checksums match with zero extraction failures. A separate full-byte hash
pass over 2,000 Skyrim mesh payloads matches before/after at both worker counts.
Raw runs, benchmark sources and binaries remain local under
`/tmp/perf003-archive-*`; summary: `/tmp/perf003-worker-archive-summary.json`.

Native 1920x1080 balanced/TAA Balmora approach/retreat/revisit diagnostics disable
cooked-cell caches and use six streaming workers, MAILBOX and three GPU slots.
Before, after and after-with-validation runs each finish with 45 loads, 10
evictions, zero wasted/unavailable cells and 35 resident chunks. A longer repeated
corridor finishes with 60 loads and 25 evictions, again zero wasted/unavailable
cells and 35 resident chunks. The validation route and synthetic Vulkan smoke
report no VUIDs/validation errors, and shutdown reports no renderer-owned live
image handles. Existing actor-residency warnings occur before and after; these
fly-camera diagnostics do not certify ordinary-input gameplay boundaries.

The longer process-memory trace peaks at 1365.96 MiB RSS. Median sampled RSS is
1308.27 MiB at 15–25 seconds, 1340.23 MiB at 25–35 seconds and 1345.94 MiB
thereafter while residency settles. This is a retained working-set observation,
not a memory-leak proof or finite pending-byte acceptance gate. Raw RSS, routes,
CSV, captures and logs remain in `/tmp/perf003-stream-{before,after,after-timing,memory}/`;
publication summaries are in `/tmp/perf003-worker-stream-summary.json`.

Publication targets still fail, including a 2.395 ms measured publication maximum
in the longer run without chunk timing logs. Other diagnostic runs include debug
logging, validation or different OS cache history and are not matched reference
performance controls. No publication or frame-pacing pass is claimed.

Verification: final optimized build, 66/66 CTest and 48/48 reporter tests pass.
Logs: `/tmp/perf003-worker-io-{build-final,ctest,reporters,vulkan}.log`. PERF-003
remains Partial; shared upload/backlog/latency limits, foreground slicing and
reference-host enforcement remain required.
