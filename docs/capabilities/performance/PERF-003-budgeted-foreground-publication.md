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
