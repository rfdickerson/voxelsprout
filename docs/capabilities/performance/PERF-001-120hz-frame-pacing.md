# PERF-001: 90 Hz Frame Pacing Milestone

Status: Implemented

The user approved replacing the 120 Hz completion target with a 90 Hz milestone.
On 2026-10-06, the user accepted closure against the 90 Hz rendering-capacity
gate with MAILBOX. Uniform physical 90 Hz display updates and the optional
90 FPS limiter are separate follow-up diagnostics, not completion requirements.
120 Hz remains a stretch target. The filename is retained for existing links;
measurements below the historical-evidence heading retain their original gates.

## Goal

Iridius should sustain the 90 Hz update/render budget with stable frame times
and MAILBOX presentation on the project's reference hardware and representative
Morrowind workloads.

Performance is defined in terms of frame time and frame-time stability, not average FPS alone.

At 90 Hz, the total frame budget is approximately:

    1000 / 90 = 11.111… ms/frame

Sustained average frame rate must not conceal periodic stalls, microstutter, or frame-pacing instability.

## Reference presentation configuration

PERF-001 assumes MAILBOX presentation on the reference surface, with three GPU
frames in flight. Acceptance runs must explicitly request mailbox and verify
that the runtime selected MAILBOX; a fallback mode is not mailbox acceptance
evidence. Record the actual swapchain image count separately from the GPU frame
slot count (the current MAILBOX policy requests five images with three GPU
slots; the local driver supplies five).

FIFO remains a diagnostic comparison and a runtime fallback on surfaces without
MAILBOX support. Keep the frame-time and stutter thresholds below unchanged.
Accepted presents and CPU loop intervals do not establish displayed cadence:
MAILBOX can replace queued frames. Uniform physical 90 Hz display cadence is
a separate diagnostic and is not required to complete this rendering-capacity
milestone; no claim of uniform display cadence follows from its acceptance.

Preloaded-route profiling may isolate steady rendering after resources settle,
but must be labeled separately from streaming traversal acceptance. Initial
loading and rehearsal are outside the measured window; later stalls inside that
window remain in the distributions.

## Current milestone configuration and evidence

The milestone is **90 Hz at native 1920x1080 with the balanced quality preset**
on Intel Core Ultra 7 258V / Intel LNL, AC power and settled performance policy.
Use the Balmora cross-cell streaming route, actors enabled, 240 warm-up frames,
1200 measured frames, three timing repetitions and separate allocation runs.
The reference retains TAA, XeGTAO, a 2048 near shadow map, 1024 far maps and
quarter-resolution reflections; GI is disabled. Pin the build, route, effective
quality settings, power policy and presentation configuration in each report.
Preloaded profiling and reduced scene resolution do not satisfy this milestone.

The current reference uses explicit X11/XWayland, seven swapchain images,
three GPU frame slots and the desktop's fixed 120 Hz mode with VRR disabled.
The runtime default remains five MAILBOX images; these are benchmark controls.
Fresh calibration and an independent holdout each pass all three timing runs
and separate allocation/regression checks. Holdout aggregate GPU p95 is
10.110 ms, giving approximately 1.001 ms against the 90 Hz rendering budget;
wall-interval p95 is 10.982 ms, p99 11.726 ms, maximum 14.159 ms and
p99-minus-median 2.679 ms, with zero long frames. Every repetition passes.

The committed rendering-capacity reference is `benchmarks/balmora-90hz.json`.
Reproduce on the reference host with AC power and settled performance policy:

```bash
./iridius-bench balmora --resource-mode streaming --extent 1920x1080 \
  --quality balanced --render-scale 1 --present-mode mailbox \
  --present-completion disabled --wsi x11 --swapchain-images 7 \
  --max-fps 0 --target-90hz
```

Calibration records effective quality, native framebuffer extent, actual optimized
CMake build type, reference CPU/GPU, AC/performance policies, window platform,
swapchain configuration and compositor mode/VRR policy. A strict target failure
cannot overwrite a calibration. Other configurations require separate calibration.
`--target-120hz` remains a historical stretch comparison.

PERF-001 is **Implemented** against the user-approved MAILBOX rendering-capacity
milestone. The separate displayed-cadence diagnostic has not passed.
With VRR disabled, three fullscreen X11 runs capped at 90 have CPU interval
p95 11.154–11.155 ms, above the exact 1000/90 ms limit. Native X Present
feedback covers all 1200 measured submissions per run but records 438–466
duplicate completion timestamps and 3–6 skipped presents. Distinct native
completion interval p95 is 25.032–25.098 ms. These events are not evidence of
uniform physical 90 Hz updates on the fixed 120 Hz configuration.

VRR off does not remove Wayland stalls: matched uncapped repeats still reach
34.394–40.927 ms. A diagnostic zero-timeout acquire returns NOT_READY quickly
before the blocking retry waits for an image. Seven images alone also fail.
Matched X11 controls and the full independent reference pass, identifying the
presentation path as the remaining source of those acquire outliers.

Evidence remains local in `/tmp/perf001-reference-90hz-vrr-off/`,
`/tmp/perf001-reference-90hz-vrr-off-holdout/`,
`/tmp/perf001-wsi-vrr-off-controls/` and
`/tmp/perf001-x11-fullscreen-vrr-off/`. Native feedback uses X Present UST/MSC
server clocks and present serials, joining accepted-present ordinals rather than
GPU submission IDs. Skips and duplicate timestamps remain explicit failures;
feedback collection requires a separate instrumented calibration. The optional
`--target-display-90hz` gate enforces coverage and unchanged cadence limits.

Verification: optimized build passes, all 66 CTest targets and 45 reporter tests
pass, and the imported-scene Vulkan smoke with acquire diagnostics and Khronos
validation passes without reported validation errors. The saved independent
holdout also passes against the committed reference budget. Logs are
`/tmp/perf001-final-{ctest,reporter,validation}.log`.

## Required Behavior

### PERF-001-A: 90 Hz milestone

Under the project's defined reference scene and reference hardware configuration,
Iridius should sustain the 90 Hz update/render budget with selected MAILBOX
presentation. Acceptance uses uncapped rendering capacity, not deliberate
limiter waits or an exact 90 Hz physical display cadence.

Steady-state frame time should normally remain within the 1000 / 90 ms frame budget.

### PERF-001-B: Stable frame pacing

Frame times should remain consistent during steady-state execution.

Performance verification must record frame-time distributions rather than only average FPS.

At minimum report:

- median frame time
- p95 frame time
- p99 frame time
- maximum frame time
- frame-time standard deviation or equivalent jitter metric

### PERF-001-C: No microstutter

After scene warm-up, routine engine operation must not produce recurring frame-time spikes that are perceptible as microstutter.

For the reference benchmark, the initial target is:

- median frame time <= 1000 / 90 ms (approximately 11.11 ms)
- p95 frame time <= 1000 / 90 ms (approximately 11.11 ms)
- p99 frame time <= 13 ms
- no routine frame > 16.67 ms
- p99 - median frame time <= 3 ms

Exceptional events such as initial application startup may be measured separately.

The median/p95 gate uses the exact `1000 / 90` value, not rounded 11.11 ms.
The 13 ms p99 limit permits a short deadline overrun at the new cadence;
the existing 3 ms jitter and 16.67 ms routine-long-frame limits are unchanged.
These thresholds may be refined as representative workloads and reference hardware are established.

### PERF-001-D: No hidden synchronous stalls

Steady-state gameplay systems should not introduce avoidable synchronous work capable of causing frame-time spikes.

Examples that require particular scrutiny include:

- synchronous asset loading
- shader compilation
- terrain generation
- physics-mesh construction
- resource uploads
- world-cell activation
- filesystem access
- large memory allocations
- blocking synchronization with worker threads or GPU work

Expensive work required by these systems should be scheduled or amortized appropriately where practical.

### PERF-001-E: Benchmark reproducibility

Performance tests must use deterministic or sufficiently controlled scenarios so regressions can be distinguished from ordinary run-to-run variance.

Benchmark results should include:

- scenario identifier
- build configuration
- frame count
- warm-up period
- relevant hardware information
- frame-time distribution

Release or optimized builds should be used for performance acceptance testing.

## Stutter Regression Testing

Representative automated scenarios should record individual frame times.

A performance regression should fail verification when a change:

- causes the agreed frame-time thresholds to be exceeded
- introduces recurring long-frame spikes
- materially increases frame-time variance
- introduces a new synchronous stall during normal gameplay

Average FPS alone must not be used as the acceptance criterion.

## Definition of Done

PERF-001 is Implemented when:

- a repeatable frame-time benchmark exists
- Iridius can record per-frame timing data
- median, p95, p99, maximum, and jitter statistics are reported
- a representative scene satisfies the project's 90 Hz frame budget
- automated verification can detect an intentional frame-time stall
- performance regression thresholds are enforced on suitable reference hardware

### Completion verification (2026-10-06)

All Definition of Done criteria are satisfied on the pinned reference:

- The deterministic Balmora streaming benchmark records per-frame CPU/GPU,
  wall-interval and presentation data after warmup.
- Reports contain median, p95, p99, maximum and jitter distributions.
- Three calibration runs and three independent holdout runs pass the unchanged
  90 Hz capacity thresholds, with separate allocation checks.
- Reporter tests inject recurring stalls and reject threshold violations.
- The committed reference budget enforces host, power, route, quality and
  presentation identity along with regression limits.
- The optimized build, 66 CTest targets, 45 reporter tests and Vulkan validation
  pass. The independent holdout passes the committed budget.

The accepted configuration is X11/XWayland, seven MAILBOX images, three GPU
frame slots, native 1920x1080 balanced/TAA and AC/performance policy. Wayland
acquire stalls, limiter overshoot and physical display cadence remain follow-up
work outside this accepted configuration. Earlier Partial conclusions below
record the evidence available at their dates and are superseded by this closure.

## Deadline pacing follow-up (2026-10-06)

The application now has an opt-in maximum-FPS limiter: `ODAI_MAX_FPS=90`.
The benchmark exposes it as `--max-fps 90`; zero remains the default for capacity
runs. Following [Godot's deadline accumulator](https://github.com/godotengine/godot/blob/master/core/os/os.cpp),
the engine advances a monotonic target by an integer-microsecond period, sleeps
only when early and bounds schedule debt to one period after a stall. It does
not add a full-frame delay after late work. No busy wait is used.

Pacing waits happen after CPU profiling and heap markers close. CSV's versioned
pacing extension records the requested rate, actual wait and deadline lateness;
wall intervals still include waits and reporting overhead. Benchmark reports and
calibrations fingerprint the pacing configuration. The 90 Hz capacity gate
rejects capped reports, so intentional idle time cannot qualify throughput.

A separate 7200-frame conditioning run preceded three interleaved matched pairs:
native 1920x1080, balanced/TAA, actors enabled, streaming Balmora, MAILBOX,
present completion disabled, 240 warm-up and 1200 measured frames. The Linux
performance power profile was settled before measurement and restored to
balanced afterward. Evidence: `/tmp/perf001-deadline-controls/`.

| Mode / repetition | Median ms | p95 ms | p99 ms | Maximum ms | p99-minus-median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| uncapped-0 | 8.7801 | 10.5068 | 11.2874 | 48.8823 | 2.5073 |
| paced-0 | 11.1111 | 11.1480 | 11.1608 | 12.1947 | 0.0497 |
| paced-1 | 11.1108 | 11.1523 | 11.1623 | 12.2229 | 0.0515 |
| uncapped-1 | 8.6037 | 10.5636 | 11.6025 | 29.3879 | 2.9988 |
| uncapped-2 | 8.7177 | 10.3533 | 11.2292 | 31.9681 | 2.5115 |
| paced-2 | 11.1111 | 11.1490 | 11.1626 | 20.2182 | 0.0515 |

All three paced repetitions satisfy the unchanged 3 ms jitter limit, reducing
jitter from 2.51–3.00 ms to 0.050–0.052 ms. This does **not** establish the complete
milestone: paced p95 is 11.148–11.152 ms, above exact 1000/90 ms, and repetition 2
contains a 20.218 ms frame dominated by an 18.469 ms swapchain-acquire wait. The
uncapped repetitions also contain 29–49 ms acquire-dominated outliers. None are
excluded from the distributions. A clock limiter cannot eliminate WSI stalls or
prove physical displayed cadence. PERF-001 remains Partial.

Optimized build, all 66 CTest checks and all 39 reporter checks pass. Deterministic
scheduler tests cover disabled/invalid limits, preserved phase after sleep
overshoot, ordinary late frames and bounded recovery after long stalls. CSV
checks preserve frame attribution; reporter checks reject missing/invalid pacing
telemetry, calibration mismatches and capped capacity evidence. Logs:
`/tmp/perf001-deadline-{build,ctest,reporter}.log`.

## Historical 120 Hz investigation

The following measurements, verdicts and completion plans describe the former
120 Hz target. They are retained as evidence, not the current acceptance contract.
Use the 90 Hz requirements above for milestone completion; do not retroactively
rewrite historical results or mark the capability implemented from p95 alone.

## Current stall fixes and verification

The recent work addressed two distinct sources of stalls. Full-route preload
first isolated steady rendering from cell loading; per-pass timings and opt-in
CPU probes then separated command recording from image-acquisition waits.
MAILBOX presentation and three GPU frame slots remain the reference settings.

| Issue | Cause established by the investigation | Implemented change | Verification |
| --- | --- | --- | --- |
| Recurring 12–24 ms CPU recording spikes | A new primary command buffer was allocated every frame. Pool reset retained the old handles, causing unbounded buffer accumulation and recurring Intel driver command-batch slab growth. | Allocate one primary buffer per GPU frame slot during initialization; reset and re-record it only after that slot's timeline retires. Check reset failures and release the buffer through pool destruction. | Three optimized runs keep maximum residual render work below 1.93 ms. Vulkan regression counts zero new loader allocation calls across 64 submitted steady frames. |
| Long swapchain acquisition waits | Mesa Wayland explicit synchronization waits for the compositor to submit an image's release fence when no suitable image is available. The previous MAILBOX configuration supplied four images for three GPU slots. | Request GPU slots plus two presentation images: five images for three slots, clamped to surface limits. Keep the GPU submission limit at three and preserve FIFO policy. | Isolated four/five-image controls reduce acquisition p99 from 0.774–0.977 ms to 0.088–0.107 ms. Three uninstrumented runs of the completed benchmark path show acquisition p99 0.083–0.091 ms and zero intervals over 16.67 ms. |
| Unused capture work during profiling | The scheduled endpoint screenshot prepared capture and recorded a GPU copy on every warmup and measured frame. This also implicitly selected the capture wait budget. | Prepare benchmark still capture only when the endpoint is due. Explicitly retain the one-second bounded benchmark wait policy, independently of capture; retain ordinary screenshot warmup and video behavior. | Each measured run retains all 1200 GPU-attributed frames with zero skipped attempts or rejected presents. Endpoint RGB capture remains valid at 768x432. |

Command-buffer ownership lives in
[`FrameResources`](../../../src/render/backend/vulkan/renderer_backend.h), with
allocation/destruction in [`frame.cc`](../../../src/render/backend/vulkan/frame.cc)
and reuse in [`frame_run.cc`](../../../src/render/backend/vulkan/frame_run.cc).
The surface-bounded image policy lives in
[`swapchain_policy.h`](../../../src/render/swapchain_policy.h) and is applied by
[`createSwapchain`](../../../src/render/backend/vulkan/init.cc).
Benchmark still preparation is gated in
[`BethesdaApp::onRender`](../../../src/games/bethesda/bethesda_app.cc).

These changes reduce the observed stalls without filtering measured frames or
relaxing the acceptance thresholds. Optimized CTest passes 66/66, reporter tests
pass 22/22, and standalone Vulkan smoke passes with Khronos validation. Detailed
measurements, controls and local evidence paths are recorded in
[command-buffer reuse](#command-buffer-reuse-fixes-recurring-recording-stalls) and
[Wayland acquisition](#wayland-acquisition-release-fence-investigation) below.

PERF-001 remains **Partial**. The user-approved p99-minus-median limit is now
**3 ms**. The latest three preloaded repetitions, with spreads of 2.343, 2.368
and 2.256 ms, satisfy that limit and all other strict timing/submission checks.
One acquisition still took 9.972 ms, although its full frame interval remained
below 16.67 ms. Remaining acceptance work is streaming traversal and native
1080p verification, reference-hardware regression enforcement, and displayed
120 Hz cadence evidence. A specific compositor scheduling cause for rare
release-fence delays has not been established.

## Current verification (Intel Core Ultra 7 258V / Intel LNL, 768x432)

`./iridius-bench balmora --resource-mode streaming --present-mode mailbox --target-120hz`
records median, p95, p99, maximum,
standard deviation, and count of frames over 16.67 ms, then enforces the
thresholds above. Its CTest fixture injects recurring 25 ms frame stalls into
raw samples and confirms the strict gate fails. Optimized runs use the fixed
Balmora route and retain CSV/report evidence locally.

Morrowind generated navigation previously took 15–25 ms on the main thread at
each cell arrival. Cell workers now prepare the same navigation data before
publication; resident-cell navigation publication measures about 0.01 ms in
the local probe. Existing path behavior remains covered by navigation tests.

The optimized three-run Balmora measurement after that change reported frame
interval median 8.329 ms, p95 8.804 ms, p99 15.372 ms, maximum 35.958 ms,
and 22 frames over 16.67 ms across all repetitions. The 120 Hz gate therefore
fails. Remaining work includes amortizing streamed renderer vertex conversion
and collision publication (observed 4–14 ms per arriving cell), and verifying
presentation jitter on a fixed reference display. The local Vulkan surface
exposes FIFO presentation even when immediate mode is requested. Keep this
capability Partial until the strict gate and full suite pass together.

## Native 1080p Balmora work — 2026-10-03

The user permits a short initial asset-loading phase for the starting cell.
Keep that phase outside steady-state measurements, and keep cross-cell traversal
acceptance separate. `balmora-cell` now moves within Balmora exterior cell
(-3,-2), with streaming enabled, 240 warm-up frames and 1200 measured frames.
Both scenarios accept `--extent 1920x1080`; render scale stays 1 and the runtime
framebuffer and swapchain extent must match. Use separate local budgets rather
than replacing the committed 768x432 budget.

The application now retains TES3 actor instances, uploaded templates, textures,
clips and animation clocks across residency refreshes. It pins an immutable
actor-reference catalog instead of rescanning every placed object. The optional
Balmora Skyrim guard templates prepare during exterior startup and are reused
on later visits; their publication remains restricted to the city radius.
Initial nearby actor assembly may complete during loading. Subsequent refreshes
attempt at most one new actor template, retain activation proxies meanwhile,
and avoid repeatedly rebuilding failed optional geometry. Free instance slots
are selected around retained actors. No scene/cache serialization changes.

On Intel Core Ultra 7 258V / Intel LNL, optimized native 1920x1080 / FIFO:

| Scenario/run | Median ms | p95 ms | p99 ms | Max ms | Stddev ms | >16.67 ms |
|---|---:|---:|---:|---:|---:|---:|
| Original traversal diagnostic | 13.524 | 25.780 | 39.101 | 581.505 | 22.982 | 139 |
| Final traversal 0 | 13.276 | 25.888 | 32.499 | 85.135 | 5.822 | 127 |
| Final traversal 1 | 14.847 | 27.954 | 42.818 | 121.615 | 7.508 | 394 |
| Final traversal 2 | 16.832 | 30.622 | 46.652 | 168.857 | 8.547 | 633 |
| Resident cell 0 | 12.032 | 14.187 | 19.700 | 26.124 | 1.897 | 21 |
| Resident cell 1 | 12.067 | 14.092 | 19.044 | 26.466 | 1.823 | 19 |
| Resident cell 2 | 12.059 | 15.235 | 19.345 | 33.992 | 2.049 | 31 |

Evidence: `/tmp/perf001-1080-before`, `/tmp/perf001-1080-amortized`, and
`/tmp/perf001-1080-cell`. Intermediate runs overlapping compilation were
excluded. The original diagnostic is one repetition, not a calibrated baseline;
run-to-run GPU slowdown in traversal remains a limitation of this comparison.
The final traversal logs verify no post-start refresh builds more than one mesh.
Resident-cell measured frames contain no arriving-cell publication; tick maxima
are 9.73–11.11 ms, and the largest intervals include substantial residual render
work. This does not establish a driver/WSI cause.

The short initial load and actor retention remove the repeated whole-crowd
rebuild mechanism, but neither scenario passes the strict 120 Hz gate. In
particular, entering the city still adds guard publication, actor preparation,
and whole-cell renderer/gameplay work to the frame. GPU median in the resident
cell is about 12 ms, already above 8.33 ms. Render-side spikes remain even in a
resident cell. Keep the capability Partial; startup loading permission does not
waive the post-warm-up stutter criteria or cross-cell traversal acceptance.

Reports now retain each timing repetition, and the strict gate evaluates each
one instead of accepting the median of three p95/p99 values. Synthetic tests
cover one failing repetition among two passing runs, explicit 1080p extent,
incomplete repetitions and non-finite pacing data. Verification: optimized build,
all 66 configured CTest tests and 13 reporter tests pass. The Vulkan imported-scene
smoke passes with Khronos validation enabled after adding the installed SDK's
layer library directory to `LD_LIBRARY_PATH`. The opt-in TES3 preservation probe
passes for one uploaded startup actor in `/tmp/perf001-actor-preservation`; this
is not yet a populated-crowd or teleport/revisit regression test.

## Completion plan — streaming and presentation are P0

This is an investigation and implementation plan, not evidence of a completed
optimization. It builds on HARNESS-005 and must preserve WORLD-003 residency and
persistence behavior, PHYS-001 static collision, and PHYS-002 terrain collision.
Keep the existing imported-scene path and serialized scene/cache layouts.

### Evidence reviewed on 2026-10-02

Reanalysis of the three retained optimized runs in
`/tmp/iridius-perf-001-nav/timing-*/frames.csv` gives:

| Metric | Run 0 | Run 1 | Run 2 |
|---|---:|---:|---:|
| Frame interval p95 (ms) | 8.795 | 8.804 | 8.827 |
| Frame interval p99 (ms) | 13.879 | 15.519 | 15.372 |
| Maximum frame interval (ms) | 29.321 | 35.958 | 34.683 |
| Frames >16.67 ms | 7 | 8 | 7 |
| Tick p99 (ms) | 7.867 | 9.807 | 9.409 |
| GPU p95 (ms) | 5.988 | 5.928 | 5.903 |

Fourteen of the 22 long intervals have a preceding tick of 15.7–28.3 ms;
the other eight have a preceding render call of 16.7–35.9 ms. Tick spikes
recur around route frames 556, 954–956, and 1341–1355. This supports tackling
cell arrival work first while investigating render/wait outliers separately.
It does not establish that the eight render outliers are all WSI stalls.
GPU samples are delayed readbacks and cannot yet be paired with those frames.

The saved aggregate `report.json` predates the reporter's worst-maximum and
summed-long-frame handling: it reports 34.683 ms and eight long frames. Use
the raw runs above for this diagnosis and regenerate reports for acceptance.
No new live GPU measurement was made for this investigation.

`/tmp/iridius-chunk-probe.log` provides phase evidence, not acceptance timings
(its short diagnostic run has no warmup). For cell (-5,0), renderer addition
took 9.30 ms, followed by callbacks reporting 5.03 ms under `physics`, 1.62 ms
under `collision`, and 0.014 ms under `navigation`. Within renderer upload,
vertex stream allocation/conversion took 6.71 ms. Crucially, `physics` measures
all of `cacheBethesdaCollisionCell`, including runtime object registration,
gameplay sidecar loading/compilation/writing, and gameplay residency updates;
it is not a measurement of Jolt insertion alone.

### Frame attribution and wait timings — implemented 2026-10-02

CSV schema 2 now pairs each start-to-start interval with the CPU frame that
produced it. Terminal intervals remain missing. Graphics submission IDs link
deferred GPU readbacks to their original frame; `attributed-frames.csv` retains
the measured window after that join. The benchmark collects three trailing
frames outside the measured window for interval completion and GPU readback.

Frame-slot, acquire, present, and transfer waits are exported, including on
renderer early returns. Reports expose tick/render and residual CPU/render work
distributions, plus skipped-submission and rejected-presentation counts. Missing
GPU data is not repeated, and the reader rejects ambiguous or invalid records.
See HARNESS-005 for the complete timing contract.

Verification: the optimized runtime and smoke target built; engine statistics
tests and all ten Python reporter tests passed. The Vulkan smoke test passed
with validation requested, including checks that GPU samples refer to prior
submissions. A single optimized Balmora probe retained in
`/tmp/iridius-perf-attribution` yielded 1200 attributed frames, 100% GPU coverage,
and zero skipped submissions or unaccepted presents. Frame 342 took 32.104 ms:
31.656 ms was acquire wait, with 0.358 ms residual render work. Separately,
frame 956 took 23.937 ms with 21.990 ms in tick. The run's p95 was 8.823 ms and
p99 13.999 ms, so PERF-001 remains Partial. This instrumentation does not fix
either source of jitter, and one probe is not the three-run acceptance gate.

### Remaining attribution work

Historical unversioned CSV files require attributing row N's interval to N-1;
do not apply that correction to schema 2 files.

Schema 3 adds frame-aligned tick stages for session, actors, streaming, cell
arrival, gameplay publication, collision, navigation, and eviction. An optimized
1200-frame Balmora diagnostic run is recorded in PERF-002: a 21.20 ms tick
included 13.31 ms renderer chunk addition and 4.32 ms living-world upsert;
another frame spent 11.32 ms removing a navigation cell. The CSV and report
retain these timings for prioritizing worker preparation and bounded cleanup.

The next instrumentation work is:

- Record cell coordinates, publication stage, stage duration, uploaded bytes,
  pending work, and retirement cost without synchronous per-cell logging in
  acceptance runs. Further split renderer chunk addition and navigation
  retirement where the new stage timings show large costs.
- Preserve individual presentation feedback records keyed by present ID where
  supported. Missing feedback must remain unavailable, not zero or a repeated
  last value. `actualPresentDeltaMs` currently means actual minus earliest
  presentation time; it is not an inter-presentation interval.

Existing regression tests cover synthetic tick/wait stalls, delayed GPU results,
warmup/endpoint boundaries, and skipped submissions. Extend these as cell and
presentation event attribution is added.

### P0: remove whole-cell work from the frame deadline

Relevant code: `CellStreamer::applyCompletedLoads` in
`src/import/bethesda/cell_streamer.cc`, `uploadImportedSceneInternal` in
`src/render/backend/vulkan/chunk_upload.cc`, and the preparation/residency
callbacks in `src/games/bethesda/bethesda_app.cc`.

The current 6 ms apply limit is checked only between cells and always permits
one complete cell. Reducing the cell count or that limit cannot bound one
oversized arrival. Implement resumable preparation and publication:

1. Move gameplay sidecar reads, cache-miss compilation, and atomic cache writes
   out of `upsertMorrowindGameplayCell` on the frame thread. Prepare against an
   immutable content snapshot with its fingerprint and cell generation. Keep
   mutable runtime object/script publication on the owning thread; apply current
   saved overrides there. Prepare the lightweight `CollisionWorld` terrain and
   triangle buckets on workers too; Jolt shapes and generated navigation already
   have worker preparation paths.
2. Split renderer CPU preparation from device publication. Perform vertex normal
   and color packing, shadow stream construction, and large vector allocation
   off the frame thread. Bindless/material remaps require renderer-owned slots:
   either give a preparation job an immutable mapping with pinned lifetime or
   apply bounded remap batches after pure preparation. Keep Vulkan calls inside
   `src/render/`. The current large-cell thread fan-out still joins inside upload;
   it is synchronous, and ordinary Balmora cells are below its 200k threshold.
3. Add a small explicit pending-cell state machine: prepared, uploading, ready
   to publish, resident, or cancelled. Limit both CPU work and upload bytes per
   frame, resuming oversized cells over several frames. Start with a measured
   1 ms CPU publication allowance as an engineering target, then tune using
   actual headroom; it is not a replacement for the full frame acceptance gate.
   Defer on exhausted upload capacity rather than waiting for a free slot.
4. Commit rendering, collision, navigation, and gameplay residency coherently.
   `markLoadFinished` currently precedes renderer upload and callbacks; staged
   work needs a distinct pending state so an incomplete cell is not treated as
   playable. Preserve old resident resources until a replacement is ready.
   Recheck cancellation and visibility generations before publication. Requeue
   stale collision preparation instead of synchronously rebuilding a mesh when
   enable state changed during preparation.
5. Include cleanup in the budget: scene destruction, slot releases, retired GPU
   resources, water/light table rebuilds, and broad-phase optimization. The latter
   currently runs when streaming becomes idle, which is still inside gameplay.
   Bound pending CPU/GPU memory and prioritize nearby collision so amortization
   does not turn a hitch into missing floors or an ever-growing queue.

Verification must cover oversized cells making progress across frames, cache hit
and miss, exhausted upload capacity, teleport/cancel during upload, eviction and
revisit with persistent state, visibility changes during preparation, failed
publication cleanup, and unchanged collision/navigation results. Reuse residency,
physics, navigation, bindless, GPU-arena, and Vulkan smoke coverage. Confirm a
streamed arrival adds no synchronous cache I/O or worker join to the frame path.

### Presentation investigation — 2026-10-04

Added stationary Balmora and explicit FIFO/mailbox controls, WSI/session and
monitor inventory, surface modes and swapchain image count, plus opt-in
submission-keyed renderer and application-loop diagnostics. Benchmark hardware
fingerprints include display inventory, image count and presentation-completion
capability state. Diagnostic logs remain disabled in acceptance runs.

The initial diagnostic sweep (before SDK 1.4.363.0) used one 1200-frame run per
control after a 240-frame warm-up. Temporary files from that sweep were lost during
an interrupted session; these figures are retained from the notes as exploratory
evidence. The later captures below are stored under
`captures/perf001-completion-sdk363/`.

| Control | Median ms | p95 ms | p99 ms | Max ms | Stddev ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stationary 768x432 FIFO | 8.36 | 14.64 | 15.40 | 30.89 | 5.41 |
| Resident motion 768x432 FIFO | 8.33 | 9.05 | 16.57 | 40.67 | 1.82 |
| Resident motion 768x432 mailbox | 4.13 | 5.33 | 8.79 | 15.11 | 1.06 |
| Stationary 1920x1080 FIFO | 18.37 | 20.46 | 22.38 | 45.13 | 1.74 |
| Resident motion 1920x1080 FIFO | 17.13 | 19.95 | 26.25 | 34.80 | 2.43 |
| Resident motion 1920x1080 mailbox | 11.85 | 13.72 | 19.70 | 25.22 | 1.81 |
| Streaming 768x432 FIFO | 8.29 | 21.14 | 29.18 | 88.11 | 6.00 |

The old GNOME Wayland inventory had an external 120 Hz DP-1 and a 60 Hz eDP-1;
Mutter and GLFW disagreed about the primary monitor, and the window-to-output
mapping was unavailable. In the resumed captures only DP-1 at 3840x2160@120 Hz
was active. VRR state and actual displayed cadence remain unverified. FIFO used
three swapchain images, and the surface supported MAILBOX and FIFO.

The diagnostic timings separated several causes. A resident-motion FIFO frame
at 768x432 spent 39.03 ms acquiring an image; a CPU GI occupancy rebuild took
14.64 ms on a later moving frame. A streaming interval spent 80.17 ms in tick
work. At 1080p, one long application poll-zone stall was later traced to
`glfwPollEvents` itself (23.77 ms during warm-up); other long poll-zone stalls
did not recur. These CPU costs remain independent of presentation pacing.

### Present completion pacing — 2026-10-04

SDK 1.4.363.0 is selected in the optimized build, ahead of the shared vcpkg
headers. The active Intel Wayland surface and device expose the `VK_KHR_present_id2`
and `VK_KHR_present_wait2` features. The renderer checks the device features and
per-surface capabilities, enables both device extensions, sets both required
swapchain flags, attaches monotonically increasing present IDs, and resolves the
wait function through `vkGetDeviceProcAddr`. Unsupported devices or surfaces use
the existing FIFO path.

The renderer tracks at most two accepted presents per swapchain, independently
of its two GPU frame slots. It polls the oldest completion without blocking while
there is room. At capacity it waits up to 20 ms before acquiring an image. A
successful wait retires accepted IDs through its target; timeout keeps the IDs
and acquire semaphore untouched. Three full-queue timeouts disable completion
pacing for that swapchain and resume normal FIFO submissions. Swapchain recreation
waits for device idle before resetting IDs and the timeout count. The benchmark
can compare this path with `--present-completion enabled|disabled`; the default
`automatic` follows runtime capability checks.

The display API does not promise a precise relationship between wait completion
and scanout; a present may also have been replaced. Consequently, these waits
bound outstanding presentation work and do not prove that frames reached the
display at 120 Hz. See the Vulkan specification for
[present-wait2 behavior](https://docs.vulkan.org/refpages/latest/refpages/source/vkWaitForPresent2KHR.html)
and [swapchain flag requirements](https://docs.vulkan.org/refpages/latest/refpages/source/VkSwapchainCreateFlagBitsKHR.html).

Three optimized stationary 768x432 FIFO runs per mode measured median p95
8.99 ms with completion enabled and 8.94 ms disabled; median p99 was 16.56 ms
and 16.61 ms. The worst run maximum was 32.01 ms enabled and 25.34 ms disabled.
All six runs had full GPU coverage and no skipped submissions. Variance overlaps,
so this test does not establish a pacing improvement. A separate early enabled
run did hit 77 bounded-wait timeouts and skipped attempts, which exposed the need
for the three-timeout fallback.

At 1920x1080, the first enabled run encountered 149 timeouts and missed its final
screenshot frame. After adding the fallback, a fresh FIFO Balmora motion run
started with completion enabled, disabled it after three full-queue timeouts
during warm-up, then completed all measured frames and the endpoint capture. It
measured median 11.14 ms, p95 12.99 ms, p99 17.00 ms, maximum 23.64 ms, and zero
skipped submissions in the measured window. A same-build disabled run measured
median 11.77 ms, p95 13.26 ms, p99 18.25 ms, maximum 24.25 ms, and zero skipped
submissions. These are single runs with overlapping variance; the fallback keeps
the workload running but does not demonstrate that completion pacing fixes the
1080p stutter. The strict 120 Hz gate remains unmet.

A Vulkan validation run with completion pacing active passed with full GPU sample
coverage and no validation errors. All 66 CTest tests passed with SDK 1.4.363.0;
the focused queue, frame-stats and reporter tests also pass. PERF-001 remains
Partial: presentation completion is implemented with capability checks and a
bounded fallback, while actual display cadence, CPU GI work and 1080p pacing still
need work.

### P0: establish and fix presentation pacing

The reference log shows two graphics frames in flight, three swapchain images,
FIFO presentation, and no `VK_GOOGLE_display_timing`. Requesting immediate mode
does not establish an uncapped control on this surface. The existing graphics
timeline throttle measures unfinished GPU submissions, not images waiting for
presentation. Display scheduling is inactive without its timing extension.

1. Record the actual display refresh, monitor, WSI backend, compositor/session,
   VRR state, supported and selected present modes, image count, and available
   presentation feedback. Pin a reference display configuration for acceptance.
   Keep the calibrated 768x432 benchmark extent and optimized build.
2. Compare a stationary resident scene, the same resident camera motion, and
   the streaming route on that display. Keep route speed, scene quality, and
   sampling consistent. Use immediate/mailbox only where actually supported as
   diagnostic controls; retain the intended presentation mode for acceptance.
3. Use wait attribution to decide the fix. Frame-slot/transfer stalls require
   GPU/upload scheduling work; acquire/present stalls with stable CPU/GPU work
   require WSI queue/pacing investigation. Account for timeouts and skipped
   submissions rather than treating every main-loop tick as a displayed frame.
4. Capability-gated present-id2/present-wait2 with bounded waits and FIFO
   fallback is implemented. Retain timeout, resize, out-of-date, minimized-window
   and recreation checks. Completion limits outstanding presents; it does not
   give precise display timestamps. Verify display cadence with actual presentation
   feedback or platform evidence, separately from CPU loop intervals.

Vulkan references: [presentation modes](https://docs.vulkan.org/refpages/latest/refpages/source/VkPresentModeKHR.html),
[present wait 2](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_present_wait2.html),
and [actual presentation timing](https://docs.vulkan.org/refpages/latest/refpages/source/VkPastPresentationTimingGOOGLE.html).

### Closing the capability

- Keep the thresholds above enforced. Document that 1000/120 is 8.333333... ms:
  the literal 8.33 ms gate is slightly stricter than an exact 120 Hz refresh.
  Resolve units/rounding explicitly before final display acceptance; do not add
  a broad jitter tolerance to conceal the current 8.8 ms p95 or long frames.
- Retain per-run distributions and require every acceptance repetition to pass.
  The strict 120 Hz gate checks each run, including incomplete, non-finite, or
  mismatched timing/configuration data; regression tests cover a single failing
  repetition among passing runs.
- Run three optimized timing repetitions and separate allocation repetitions;
  retain raw frames, phase data, reference display metadata, binary/build identity,
  cache state, and report. Run diagnostic cold-cache cases separately without
  deleting the user's caches. Streaming stays enabled in the acceptance route.
- Run focused regression coverage, Vulkan validation smoke, and the full CTest
  suite. These pass with the 1.4.363.0 SDK. Enforce
  `./iridius-bench balmora --resource-mode streaming --present-mode mailbox --target-120hz`
  on a pinned reference display; the
  native 1080p gate remains unmet and shared CI exercises synthetic regressions.
- Keep PERF-001 Partial in `docs/PARITY.md` until the frame-time thresholds pass
  on the pinned reference display and displayed cadence is verified. The
  presentation-completion control comparison shows no consistent 120 Hz pass.

### GI preparation follow-up — 2026-10-04

The in-progress renderer changes prepare imported GI occupancy from immutable
resident triangle blocks on a worker after initial loading. This follow-up makes
each camera-origin request supersede older preparation even within the same scene
version. Supersession drops completed old results and cancels running work using
a separate request generation; world versions still identify scene residency.
The regression test covers two origins with the same world version, alongside
scene replacement, shutdown/restart and packed occupancy equivalence. Failed
worker completion now reports a test failure without dereferencing an empty result.

Optimized build, all 66 CTest tests, 18 Python reporter tests and the imported-scene
Vulkan smoke with Khronos validation pass. Validation retains red/blue transfer,
blocker and off-screen fixture behavior. Evidence is local in
`/tmp/perf001-worker-build.log`, `/tmp/perf001-worker-ctest.log` and
`/tmp/perf001-worker-vulkan.log`.

One fresh resident-motion diagnostic (`balmora-cell`, 240 warm-up / 1200 measured
frames, native 768x432, FIFO, present completion disabled) on Intel Core Ultra 7
258V / Intel LNL measured interval median 8.335 ms, p95 8.967 ms, p99 9.583 ms,
maximum 16.737 ms, standard deviation 0.515 ms and one frame over 16.67 ms.
GPU median was 4.241 ms with full sample coverage. Frame-thread GI occupancy
publication maximum was 0.159 ms, with 16 recorded GPU occupancy updates.
Evidence: `/tmp/perf001-worker-cell/run.json` and `attributed-frames.csv`.
The monitor inventory reports DP-1 at 120 Hz; displayed cadence remains unverified.
This single run has no matched before measurement and does not establish a
performance improvement, streaming acceptance or a 1080p result. The strict
120 Hz limits still fail; retain Partial status and require the full three-run
acceptance protocol before closing PERF-001.

### Mailbox with three GPU frames — 2026-10-04

At the user's request, the runtime now prefers MAILBOX when supported, retaining
explicit present-mode overrides and FIFO_RELAXED/FIFO fallbacks. GPU frame slots,
default queued-GPU capacity and accepted-presentation capacity are three.
Frame-indexed resources follow the existing slot count. The benchmark runs four
trailing frames to close intervals and collect all three deferred timestamp slots;
a reporter regression test verifies the three-frame readback endpoint.

The first validation trial exposed a transfer semaphore wait mask that included
RAY_TRACING_SHADER when only accelerationStructure and rayQuery were enabled.
The mask now retains AS_BUILD plus the existing vertex/fragment/compute consumers;
ray queries do not require a ray-tracing pipeline stage. The corrected optimized
build, all 66 CTest tests, 19 reporter tests and Vulkan validation smoke pass with
no validation errors. The smoke's automatic selection confirms MAILBOX and three
GPU slots; the driver supplies four swapchain images despite requesting three.

Nine sequential native 768x432 optimized timing diagnostics on Intel Core Ultra 7
258V / Intel LNL used 240 warm-up, 1200 measured and four trailing frames each.
Present completion was disabled to isolate mode and GPU-slot behavior. The same
three-slot binary ran all repetitions; FIFO is a present-mode control, not a
matched two-slot comparison. No allocation repetitions or 1080p runs were made.

| Scenario / mode / run | Median ms | p95 ms | p99 ms | Max ms | Stddev ms | >16.67 ms |
|---|---:|---:|---:|---:|---:|---:|
| balmora-cell / mailbox / 0 | 4.203 | 5.419 | 6.110 | 13.384 | 0.846 | 0 |
| balmora-cell / mailbox / 1 | 4.180 | 5.383 | 5.957 | 13.099 | 0.810 | 0 |
| balmora-cell / mailbox / 2 | 4.149 | 5.243 | 5.865 | 13.741 | 0.809 | 0 |
| balmora-cell / fifo / 0 | 8.342 | 9.082 | 9.372 | 23.830 | 0.674 | 1 |
| balmora-cell / fifo / 1 | 8.335 | 8.746 | 9.414 | 12.716 | 0.420 | 0 |
| balmora-cell / fifo / 2 | 8.329 | 8.910 | 9.413 | 23.933 | 0.740 | 2 |
| balmora / mailbox / 0 | 5.287 | 6.871 | 21.209 | 100.219 | 4.198 | 22 |
| balmora / mailbox / 1 | 7.050 | 9.994 | 32.424 | 232.737 | 8.701 | 34 |
| balmora / mailbox / 2 | 6.627 | 9.091 | 29.410 | 169.492 | 7.240 | 32 |

All runs retain 100% GPU coverage, zero skipped submissions and zero rejected
presents. All resident mailbox repetitions pass the loop-time thresholds; FIFO
controls and all streaming repetitions fail. Streaming maxima have 98.8–228.6 ms
in the streaming tick stage, including 13.1–31.6 ms renderer publication and
5.2–11.1 ms callbacks. The largest streaming frames have zero GI occupancy
publication time. These observations prioritize streaming work independently
of presentation. They do not yet explain all work inside the streaming stage.

MAILBOX can replace queued frames, and accepted presents are not scanout counts.
Faster CPU intervals therefore do not establish 120 Hz displayed cadence. This
trial is timing evidence, not the full calibrated acceptance protocol; keep
PERF-001 Partial. Evidence and binary/route fingerprints are local under
`/tmp/perf001-mailbox3-trial/` (`trial.json`, `configuration.json`, and each run's
raw/attributed CSV, metadata and runtime log). Build/validation logs are
`/tmp/perf001-mailbox3-{build,rebuild,ctest,vulkan}.log`.

### Resource-preloaded profiling — 2026-10-04

At the user's request, profiling now defaults to a full-route resource-preloaded
mode. It reuses the capture corridor pinning, waits for streaming, actor assembly,
collision broad-phase, GI preparation and GPU uploads, rehearses the route once,
returns to the start and settles again before the 240-frame warm-up. Eight
consecutive ready checks separate initial and returned-pose settling from route
motion. No frame-count ceiling can force readiness. Preparation/rehearsal frames
extend the endpoint rather than shortening the measured route. Once measurement
starts, the preload gate performs no upload fence and never excludes later stalls.

The runtime logs the exact first measured frame. Timing and allocation readers
select their window from this marker and reject missing, early or duplicate
markers. Raw preparation samples remain local for diagnosis. Each run records
resource mode and preparation-frame count. Preloaded and streaming calibration
cannot be mixed. Use `--resource-mode streaming` to retain the original unpinned
streaming acceptance route. PERF-001 explicitly assumes selected MAILBOX; the
benchmark now requests mailbox by default, and the strict gate rejects real
reports using another selected mode.

Three optimized native 768x432 MAILBOX runs with three GPU slots and present
completion disabled loaded/pinned 40 route cells before profiling:

| Run | First measured frame | Preparation frames before warm-up | Median ms | p95 ms | p99 ms | Max ms | Stddev ms | >16.67 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1815 | 1575 | 7.643 | 9.952 | 10.758 | 26.370 | 1.972 | 4 |
| 1 | 1771 | 1531 | 10.947 | 14.163 | 15.298 | 36.920 | 2.701 | 4 |
| 2 | 1763 | 1523 | 10.454 | 13.416 | 14.767 | 34.622 | 2.527 | 5 |

Each measured window has zero cell apply/upload/callback time and full GPU sample
coverage. Tick maximum is 1.421/2.838/1.959 ms across the runs; GI occupancy
publication maximum is 0.278/0.308/0.297 ms. GPU median is 7.634/10.951/10.419 ms,
and GPU p95 is 9.715/13.837/13.243 ms. The remaining long frames concentrate in
rendering/waits. Run-to-run GPU variation remains substantial and is not yet
explained. Pinning the whole corridor changes residency and resource cost versus
the unpinned streaming run; this is an isolation experiment, not a matched
optimization comparison or demonstrated 120 Hz displayed cadence.

An allocation-instrumented integration check independently began at frame 1817
(1577 preparation frames plus 240 warm-up) and selected 1200 measured samples.
This is one allocation verification run, not three allocation acceptance runs.
Optimized build, all 66 CTest tests, 21 reporter tests and Vulkan validation smoke
pass. State-machine regression coverage verifies that pending resources prevent
rehearsal/measurement, readiness interruptions delay preparation, rehearsal resets
the route, the full warm-up runs, and post-boundary stalls remain measured.

Evidence: `/tmp/perf001-preloaded-mailbox/` contains raw/attributed timing CSV,
per-run metadata, allocation verification, `trial.json` and build/route fingerprints
in `configuration.json`. Validation logs are `/tmp/perf001-preload-build.log`,
`/tmp/perf001-preload-ctest.log` and `/tmp/perf001-preload-vulkan.log`.
All three timing runs fail the strict gate. Keep PERF-001 Partial; remaining work
includes render/GPU cost, unexplained GPU variation, streaming acceptance, native
1080p acceptance and displayed-cadence verification.

### Reflection material culling — 2026-10-04

Preloaded pass attribution identified planar reflection as the largest GPU pass.
It already used a half-resolution target, mirrored-frustum page culling and a
single shaded depth-writing replay. The replay nevertheless forced every opaque
material through the two-sided pipeline. It now honors imported sidedness:
mirroring reverses winding, so single-sided materials use FRONT culling while
DRAW_BOTH materials retain no culling. Indirect batches and rigid-animation direct
replay select the appropriate pipeline. Main-view pipelines, resolution, update
frequency and authored material/scene serialization remain unchanged. Missing
single-sided pipeline creation falls back to the existing two-sided path; the
explicit prewrite diagnostic also retains the existing replay. The no-culling
debug override still disables culling in both views.

`--reflection-material-culling enabled|disabled` controls the A/B path through
`ODAI_REFLECTION_MATERIAL_CULLING`; automatic uses the optimized path. Six
optimized native 768x432 preloaded MAILBOX / three-slot runs alternated in order
legacy-0, culled-0, culled-1, legacy-1, legacy-2, culled-2, with present completion
disabled and 240 warm-up / 1200 measured frames per run:

| Mode / run | Reflection median ms | Reflection p95 ms | GPU p95 ms | Interval p95 ms | Interval p99 ms | Max interval ms | >16.67 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| legacy / 0 | 2.572 | 3.890 | 9.460 | 9.775 | 10.740 | 28.248 | 5 |
| culled / 0 | 1.861 | 2.816 | 8.484 | 8.731 | 9.780 | 23.017 | 4 |
| culled / 1 | 2.654 | 4.130 | 11.992 | 12.036 | 14.010 | 32.736 | 5 |
| legacy / 1 | 3.478 | 5.585 | 13.258 | 13.427 | 15.712 | 33.488 | 9 |
| legacy / 2 | 3.594 | 5.764 | 12.836 | 13.134 | 14.419 | 35.335 | 6 |
| culled / 2 | 2.662 | 4.194 | 11.943 | 12.108 | 14.104 | 31.249 | 5 |

Across repetitions, median reflection p95 falls 5.585 → 4.130 ms (26.1%), median
GPU p95 12.836 → 11.943 ms (7.0%), and median interval p95 13.134 → 12.036 ms
(8.4%). Individual repetitions remain authoritative for acceptance: all six
fail the strict gate. All have full GPU sample coverage, zero skipped submissions
and zero rejected presents. GPU run-to-run variation remains; these are local
A/B diagnostics, not displayed-cadence or 1080p acceptance evidence.

The existing synthetic water captures with culling disabled/enabled are
pixel-identical. A new reflected-pixel fixture independently checks a front-facing
red single-sided panel and a reversed-winding green panel: green disappears when
single-sided and returns with DRAW_BOTH, for both indirect and identity-rigid
animation direct replay. Optimized build, all 66 CTest tests, 22 reporter tests and
Khronos Vulkan validation smoke pass with no validation errors. Representative
canal captures at an elevated stationary pose retain the visible river-bank and
bridge reflections; they are visual diagnostics, not timing acceptance runs.
The original route endpoint captures are ground close-ups and cannot validate
water quality. Audit clearance against fully resident terrain before treating
that route as final visual acceptance evidence.

Timing evidence and binary/route fingerprints: `/tmp/perf001-reflection-material-trial/`.
Canal quality comparison: `/tmp/perf001-reflection-canal/`, with the local pose in
`/tmp/perf001-reflection-canal.tour`. Regression/validation logs:
`/tmp/perf001-reflection-ctest.log` and `/tmp/perf001-reflection-fixture.log`.
PERF-001 remains Partial; reflections are cheaper but the remaining render/GPU
cost and spikes still exceed the 120 Hz criteria.


### Recurring preloaded CPU spike investigation

Five optimized diagnostic runs retained MAILBOX, three frame slots, disabled
present completion, and full-route preload. The large residual CPU spikes recur
at frames 2025 and 2281 across the earlier reflection trials and the diagnostic
runs, with roughly 256-frame spacing. Streamer apply/upload work is zero at
these events, and GI occupancy publication is zero or about 0.14 ms. GPU work
remains ordinary rather than increasing by the CPU stall duration.

Opt-in `ODAI_PRESENT_DIAGNOSTICS=1` render-stage checkpoints isolate recurring
12–16 ms stalls to normal-depth prepass/SSAO command recording. Individual
prepass calls reproduce a 12.479 ms `vkCmdDrawIndexedIndirect` and a 14.837 ms
`vkCmdBeginRendering`. A subsequent thread-accounting run measures
`vkCmdBeginRendering` at 13.442 ms wall time versus 1.528 ms thread CPU time,
with two voluntary and zero involuntary context switches. The corresponding
frame has interval 21.264 ms, residual render work 15.373 ms, GPU time 8.838 ms,
frame-slot wait 5.090 ms, acquire wait 0.055 ms, and GI publication 0.136 ms.
The blocking Vulkan call therefore accounts for almost all excess render work
in that event. Validation was off; device was Intel LNL, driverVersion 109060099.

This initial trace identified blocking inside Vulkan recording calls but did not
yet establish the allocation or synchronization mechanism. The subsequent
symbolized stack and command-buffer lifetime fix below resolve the recurring
command-recording spike class. Additional route preload is not its remedy.

Local evidence: `/tmp/perf001-spike-diagnostic{,-pass,-prepass,-call,-thread}/`
contains runtime logs and attributed CSVs. These instrumented runs are diagnostic
evidence, not strict acceptance measurements. The opt-in prepass call probes include
Linux thread CPU/context-switch accounting; normal runs perform no probe clock reads.
PERF-001 remains Partial.


### Command-buffer reuse fixes recurring recording stalls

The graphics loop reset each frame slot's command pool and then allocated a new
primary command buffer every frame. `vkResetCommandPool` returns all existing
buffers to the initial state; it does not free the handles. Consequently, every
previous primary buffer remained allocated until renderer shutdown. The pool's
buffer population and retained driver resources grew throughout preload and
measurement. See the [Vulkan reset contract](https://docs.vulkan.org/refpages/latest/refpages/source/vkResetCommandPool.html).

A symbolized GDB trace at renderAttempt 2026 on Fedora Mesa 26.2.3 captures
`anv_cmd_buffer_chain_batch` → `anv_bo_pool_alloc` → `anv_slab_bo_alloc` →
`anv_slab_alloc` → `xe_gem_create`, creating a new `slab_parent` for command
batch storage. Mapping and VM binding follow on the render thread. This traces
resource growth at the same recurring recording event; debugger timings are not
used as performance evidence. The trace and matching driver symbols remain local
under `/tmp/perf001-wait-stack/` and `/tmp/perf001-debug/`.

Each of the three graphics frame slots now allocates and names one primary
command buffer during frame-resource creation. The render loop waits for the
slot's existing timeline, checks pool reset, and re-records that same buffer.
Destroying the pool releases its buffer. This bounds graphics primary handles
to three and removes per-frame command-buffer allocation/name work.

The fixed diagnostic repetition has no render-stage stalls above 4 ms and
maximum residual render work 1.823 ms, versus 15.373 ms in the prior thread
probe. Three uninstrumented optimized repetitions retain the same preloaded
Balmora route, 768x432 extent, MAILBOX, three GPU slots and disabled present
completion. All 1200 frames per repetition have GPU attribution; skipped and
rejected submissions remain zero.

| Run | Interval median | p95 | p99 | Maximum | >16.67 ms | Maximum render work |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 6.243 ms | 8.030 ms | 8.876 ms | 10.276 ms | 0 | 1.923 ms |
| 1 | 6.219 ms | 8.026 ms | 8.558 ms | 23.395 ms | 1 | 1.821 ms |
| 2 | 6.164 ms | 7.972 ms | 8.549 ms | 17.101 ms | 1 | 1.908 ms |

The periodic command-recording spikes no longer appear. The remaining long
intervals are explicitly attributed to image acquisition: run 1 frame 2522 has
17.062 ms acquire wait, 4.433 ms slot wait and 1.254 ms render work; run 2 frame
2225 has 10.409 ms acquire wait, 5.428 ms slot wait and 0.991 ms render work.
These were separate WSI waits after the command-buffer fix. The subsequent
Wayland investigation below identifies release-fence backpressure; the exact
compositor scheduling cause of rare delays remains unverified. These historical
runs failed the then-current 2 ms jitter limit (spreads 2.633, 2.339 and 2.385 ms).
They satisfy the revised 3 ms jitter limit, but runs 1 and 2 still fail the
maximum-frame and long-frame checks. Streaming/1080p and displayed cadence acceptance remain.

Verification: optimized 66/66 registered CTest tests and 22 reporter tests pass.
The standalone Vulkan smoke passes with Khronos validation and directly counts
loader allocation calls: 64 submitted steady frames allocate zero command
buffers. This regression catches a return to per-frame allocation. `xvfb-run`
is unavailable locally, so this GPU smoke is run separately from CTest.
Local measurement evidence and fingerprints: `/tmp/perf001-command-reuse-trial/`;
diagnostic evidence: `/tmp/perf001-command-reuse-diagnostic/`; verification logs:
`/tmp/perf001-command-reuse-{ctest,vulkan,reporter-tests}.log`.
PERF-001 remains Partial.


### Wayland acquisition release-fence investigation

An acquisition-only loader probe captures `drmSyncobjTimelineWait` nested inside
`wsi_drm_wait_for_explicit_sync_release` →
`wsi_wl_swapchain_acquire_next_image_explicit` → `vkAcquireNextImageKHR` on
Fedora Mesa 26.2.3 / Intel LNL / GNOME Wayland. The matching source uses
`DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE`: this CPU wait requires the compositor to
materialize an image's release fence, rather than finish its GPU work. The release
signal is forwarded to the Vulkan acquisition semaphore. This establishes WSI
image-release backpressure; it does not establish which compositor scheduling
condition delayed an individual release.

With three GPU frame slots, the previous request of three swapchain images was
bumped by Mesa to four actual images. An isolated loader override requests five
images without changing frame slots, capture work, extent, route, completion policy
or acquisition timeout. Three four-image controls have acquire p99
0.774/0.926/0.977 ms and maxima 7.046/9.526/13.442 ms; two intervals exceed
16.67 ms. Three five-image controls have acquire p99 0.107/0.088/0.103 ms and
maxima 6.792/3.012/0.932 ms; no interval exceeds 16.67 ms. These are instrumented
diagnostics, not strict acceptance measurements.

MAILBOX now requests GPU frame slots plus two presentation images (five for the
reference's three slots), respecting the surface's minimum and finite maximum.
This adds headroom for the displayed and pending images; it does not increase
the allowed GPU submissions in flight. FIFO's count policy is unchanged. The
pure image-count policy is tested for unlimited and limited surfaces, larger
surface minima, and surfaces exposing fewer images than GPU slots.

The benchmark endpoint screenshot previously called `prepareFrameCapture` on
every warmup/measured frame, adding a GPU readback copy and implicitly choosing
the one-second capture wait budget. Benchmark still capture now prepares only
when the endpoint may be saved. Benchmarks explicitly retain the same one-second
bounded wait policy, independently of capture, so unavailable images are not
hidden by 2 ms timeouts or skipped rendered frames. Ordinary screenshot warmup
and video/sequence recording retain their existing capture behavior.

Three uninstrumented optimized runs of the five-image, endpoint-only benchmark
capture path retain 1200 GPU-attributed frames each, zero skipped attempts and
zero rejected presents. MAILBOX is selected and actual image count is five.

| Run | Interval median | p95 | p99 | Maximum | Acquire p99 | Acquire maximum | >16.67 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 6.154 ms | 7.909 ms | 8.498 ms | 9.009 ms | 0.086 ms | 0.123 ms | 0 |
| 1 | 6.202 ms | 7.942 ms | 8.571 ms | 9.069 ms | 0.091 ms | 0.123 ms | 0 |
| 2 | 6.205 ms | 7.823 ms | 8.461 ms | 13.840 ms | 0.083 ms | 9.972 ms | 0 |

The isolated 9.972 ms acquisition wait remains visible: additional image headroom
reduces release-fence backpressure but cannot guarantee compositor scheduling.
All repetitions satisfy the revised 3 ms p99-minus-median jitter limit (spreads
2.343, 2.368 and 2.256 ms) and the remaining strict timing/submission checks.
Streaming/1080p and displayed 120 Hz acceptance remain;
PERF-001 stays Partial. The endpoint capture is valid 768x432 RGB data.

Optimized CTest 66/66, reporter tests 22/22 and standalone Khronos-validation
Vulkan smoke pass. The allocation regression remains 64 submitted steady frames
with zero new command-buffer allocations. Local source/stack controls:
`/tmp/perf001-acquire-probe-{default,5}/`; uninstrumented evidence/fingerprints:
`/tmp/perf001-acquisition-final/`; verification:
`/tmp/perf001-acquisition-{ctest,reporter-tests,vulkan}.log`.


A final application check after restricting deferred still preparation to
benchmarks also preserves all 1200 GPU-attributed submissions and a valid
768x432 endpoint: acquire p99 0.109 ms, maximum 0.145 ms, interval maximum
8.974 ms and zero intervals >16.67 ms. Its exact final binary fingerprint and
logs are under `/tmp/perf001-acquisition-guard-check/`. Ordinary screenshot
warmup therefore retains its original capture behavior while the benchmark path
remains verified without unused measured-frame copies.


### Jitter limit revision

The user explicitly approved raising only the p99-minus-median limit from 2 ms
to 3 ms. `validate_120hz` now enforces 3 ms; median/p95 (8.33 ms), p99 (10 ms),
maximum (16.67 ms), long-frame and submission checks retain their previous limits.
The reporter regression accepts exactly 3 ms and rejects values above it.
Re-evaluating the saved three-run `/tmp/perf001-acquisition-final/` measurements
against this gate yields no timing/submission failures in any repetition.
This closes the measured preloaded 768x432 jitter blocker, not streaming/1080p,
reference-hardware enforcement or displayed-cadence acceptance. Status remains
Partial.


### Streaming traversal at native 1080p verification

Three optimized, uninstrumented Balmora route repetitions used a verified
1920x1080 framebuffer and swapchain, selected MAILBOX, three GPU slots and five
swapchain images. Route preload and presentation-completion waits were disabled.
Each run measured 1200 frames after 240 warmup frames, with complete GPU
attribution, zero skipped render attempts and zero rejected presents. The frames
at the warmup boundary had no streamer publication work. The first run retained
a valid 1920x1080 RGB endpoint. Binary/route fingerprints, configuration, logs,
CSV attribution and verdicts remain local in
`/tmp/perf001-streaming-1080-verification/`.

| Run | Median ms | p95 ms | p99 ms | Maximum ms | p99 minus median ms | Frames >16.67 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 11.466 | 14.385 | 18.274 | 75.783 | 6.807 | 21 |
| 1 | 11.477 | 14.423 | 20.430 | 73.628 | 8.953 | 21 |
| 2 | 11.487 | 14.355 | 19.557 | 73.291 | 8.071 | 21 |

All three fail the revised strict timing gate, including the 3 ms jitter limit.
GPU medians are 11.342–11.373 ms and GPU p95 is 13.900–13.980 ms: ordinary
1080p rendering already exceeds the 8.33 ms budget. In run 0, main shading,
reflection and post-processing medians are 3.824, 2.043 and 1.312 ms respectively;
these are profiling priorities, not independently established optimization fixes.

The worst interval repeats at route frame 949–950. Streaming tick work accounts
for 70.549–73.385 ms there, while measured streamer application accounts for only
11.096–11.277 ms. Across the runs, application maxima are 25.045–27.948 ms.
Additional 40–44 ms spikes around frames 965–969 occur in the application tick
but are not explained by the measured session, actor or streaming subphases.
The remaining streaming-stage and tick-stage gaps require finer attribution
before assigning a specific cause or fix. GI occupancy publication is zero on
these worst frames. Acquisition p99 is only 0.077–0.088 ms, with maxima below
0.186 ms; acquisition is not the current limiting stage in these repetitions.

PERF-001 remains Partial. Next work must reduce native-1080p GPU cost and identify
and bound the traversal publication/tick stalls, then repeat this protocol.
This timing verification does not establish displayed 120 Hz cadence on the
local 60 Hz Wayland monitor or replace reference-hardware regression enforcement.


### Native-1080p GPU reduction investigation

The streaming verification GPU median of 11.35 ms needs about 3.02 ms (27%)
removed to reach 8.33 ms, with additional headroom for traversal and p95.
Run 0 pass medians prioritize main shading (3.824 ms), planar reflection
(2.043 ms), post (1.312 ms), shadows (1.232 ms), TAA (0.762 ms) and the
normal/depth prepass (0.655 ms). Pass medians must not be summed as an exact
frame median; conditional GI work and inter-pass costs also contribute.

A single optimized streaming 1080p trial explicitly injected
`ODAI_REFLECTION_PREWRITE=1` into the reporter's sanitized child environment.
Local evidence is `/tmp/perf001-gpu1080-reflection-prewrite-enabled/`.
GPU median/p95 were 11.141/13.169 ms; reflection median/p95/p99 were
2.018/2.953/3.252 ms, compared with baseline run 0's 2.043/3.357/3.910 ms.
This suggests improved reflection tails, not a sufficient median improvement
or a repeatably validated default change. The prewrite comparison also uses
two-sided pipelines, so a fair implementation comparison should preserve the
current material-sidedness policy in both prewrite and shading replay.

Next experiments, in order:

1. Add material-correct reflection prewrite replay and repeat matched controls.
   Preserve alpha-test/animation/LOD depth identity and mirrored winding;
   validate reflected pixels and Vulkan synchronization before considering a
   default switch.
2. Cull local lights for the reflected view. The main shader uses clustered
   masks, while `evaluateImportedLocalLights` deliberately falls back to all
   lights when `cascadeData.x` marks reflection. A reflected-camera mask needs
   its own projection and coordinates; reusing main-camera clusters is invalid.
   Measure the lighting contribution first, then preserve all intersecting
   light volumes in the replacement and test reflected lighting.
3. Attribute main-pass texture/lighting cost with diagnostic shader variants.
   Main already suppresses depth writes under the merged prepass, and default
   directional shadow PCF already uses the four-bilinear-tap tent evaluation;
   neither is a missing straightforward optimization. Separate opaque and
   alpha-tested shader variants are candidates for reducing shader branching
   and improving early depth rejection, subject to pixel equivalence.
4. Split post diagnostics into fog, bloom and grading. Tonemap currently does
   full-resolution fog integration, geometry-coverage depth gathers and six
   bloom mip samples per pixel. First seek equivalent algebra/sample reuse;
   a lower-resolution fog or bloom intermediate is a quality tradeoff requiring
   moving-view/edge validation, not an established equivalent optimization.
5. Revisit shadow caster submission/cache invalidation after those measurements.
   Preserve moving actors, light changes and streaming invalidation; avoid
   simply reducing shadow distance or update frequency to pass the benchmark.

Keep native 1080p and the same scene settings for acceptance. Lower reflection
resolution, disabled effects or temporal upscaling can be labeled comparisons,
but do not substitute for this native-resolution workload. No rendering default
was changed by this investigation; the trial is not sufficient to close PERF-001.


### Reflected-view local-light culling

Reflections now use a separate 64-bit light mask per cluster, stored after the
main-view masks in the same bounded buffer. The explicit cull pass mirrors light
centres across the selected water plane before transforming to camera space;
reflection fragments use mirrored world position and depth to select that
region. Lighting itself remains in authored world space, and the existing
sphere-versus-cluster AABB test conservatively retains intersecting light
volumes. The reflection lookup uses projected coordinates at the main grid's
extent, so the half-resolution reflection target does not index main-camera
pixel coordinates or require a different tile layout. Barriers order mask reuse
across queued frames and compute writes before compute/fragment consumers.

The path is enabled by default; `ODAI_REFLECTION_LIGHT_CLUSTERS=0` retains the
all-selected-lights diagnostic. Missing/inactive cluster resources still use
that fallback. The mask allocation is doubled (about 191 KB total at 1080p).
Existing CPU light selection and the 64-light cap are unchanged.

The strengthened Vulkan fixture uses a nonzero water plane, indirect and direct
replay, single-sided and two-sided panels, and 64 candidate lights. Filler lights
remain in the main frustum but cannot reach the panels; panel lights are sorted
into the upper mask word. A dark-versus-lit assertion verifies that local lights
actually brighten reflected pixels. This exposed the reference fallback's
undefined 32-bit shift at exactly 64 lights; it now explicitly fills the upper
word at capacity. Without that correction the new fixture fails even with
reflection clustering disabled. Final enabled/disabled captures are byte-identical
for all four emissive/local-light and sidedness cases. Both paths pass Khronos
validation with zero VUIDs. Full optimized CTest passes 66/66 and reporter tests
pass 23/23. Local fixture evidence is
`/tmp/perf001-reflection-light-validation-final/`.

Three matched optimized 1080p streaming pairs against the corrected fallback
retain MAILBOX, three GPU slots, five swapchain images and the existing
half-resolution reflection target. Each run has 1200 GPU-attributed frames,
zero skipped render attempts and zero rejected presents. Neither scene quality
nor resolution was reduced. Reflection prewrite remains disabled.

| Pair | GPU median off/on ms | Reflection median off/on ms | Reflection p95 off/on ms |
| --- | ---: | ---: | ---: |
| 0 | 11.125 / 10.737 | 1.961 / 1.439 | 3.071 / 1.956 |
| 1 | 11.229 / 10.740 | 1.956 / 1.436 | 3.066 / 1.940 |
| 2 | 11.217 / 10.727 | 1.954 / 1.443 | 3.074 / 1.978 |

Paired GPU median savings are 0.388–0.490 ms (3.5–4.4%). Reflection median falls
about 26%, and reflection p95 falls about 36%. Total GPU median is now
10.727–10.740 ms, still about 2.4 ms above the 8.33 ms target. Streaming intervals
still have 20–23 frames over 16.67 ms and 72.7–91.9 ms maxima; this GPU change
cannot remove those CPU traversal stalls. PERF-001 stays Partial. Current matched
evidence, binary/shader/route fingerprints, logs and raw CSVs are local under
`/tmp/perf001-reflected-light-ab-corrected/`. Earlier comparisons under
`/tmp/perf001-reflected-light-ab/` predate the 64-light fallback correction and
are superseded by these matched results.


### CPU streaming preparation (2026-10-05)

Attribution identified a 47.2 ms main-thread guard-template copy and repeated
35.6–38.7 ms guard texture identity hashing. These occurred even when identical
textures were already GPU-resident. TES3 geometry and animation preparation also
ran synchronously during traversal.

Guard cloning, TES3 actor geometry/clip preparation, and content-sensitive texture
keys now run on the existing streaming workers. Main-thread publication polls
ready futures without waiting, then moves prepared data into the current actor
proxy. Preparation is bounded; departed actor requests are retired and cannot
publish into a different proxy. Startup preparation remains outside the measured
route. GPU resource creation and runtime/controller binding remain on their
owning thread. Equipment changes invalidate prepared keys. Streamed cell workers
also prepare texture keys; presentation overrides invalidate these keys when they
may change source textures. No serialized scene or save layout changes.

Three optimized native-1080p streaming runs use MAILBOX, three GPU slots and five
swapchain images, with no route preload or reduced render resolution:

| Run | Interval median ms | Interval p99 ms | Maximum ms | Intervals >16.67 ms |
| --- | ---: | ---: | ---: | ---: |
| 0 | 10.786 | 13.830 | 28.473 | 9 |
| 1 | 10.778 | 14.845 | 28.266 | 10 |
| 2 | 10.780 | 14.211 | 27.890 | 11 |

GPU medians remain 10.72–10.76 ms. Compared with the earlier streaming evidence,
the roughly 73 ms worst stall falls to about 28 ms. Diagnostic guard publication
copies take about 0.003 ms; resident guard texture reuse takes about 0.1–0.2 ms.
The actor residency preservation probe passes. Local raw timings, configuration
and logs are under `/tmp/perf001-streaming-cpu-final/`; detailed attribution is
under `/tmp/perf001-streaming-cpu-publication-diagnostic/`.

The strict pacing gate still fails: p99-minus-median is 3.04–4.07 ms and long
intervals remain. Remaining worst frames include 20–26 ms cell publication and a
16.8 ms session update. Chunk diagnostics show 4–6 ms CPU bounds/GI source
extraction tails, despite negligible ray-tracing preparation. Next work must
prepare those immutable geometry products on workers and attribute the session
update before changing simulation scheduling. PERF-001 remains Partial.

Verification: optimized build succeeds, CTest passes 66/66, reporter tests pass
23/23, and the standalone Vulkan fixture passes with Khronos validation enabled
and zero VUIDs. Coverage includes prepared texture identity/reuse, malformed key
counts, changed texture content, streamed chunk publication, and existing GI and
reflection fixtures. Logs: `/tmp/perf001-streaming-verification-*.log`.


### GPU budget with explicit quality compromise (2026-10-05)

The user authorized image-quality tradeoffs. A streaming 1080p sweep retained
MAILBOX, three GPU slots, five swapchain images, shadows, GI and planar water
reflections. Output stays 1920x1080; lower scene resolutions use the existing
temporal reconstruction. No renderer default or native-quality gate was changed.

| Scene scale | Reflection divisor | GPU median ms | GPU p95 ms |
| --- | ---: | ---: | ---: |
| 1.00 | 4 | 9.859 | 11.364 |
| 0.90 | 2 | 9.574 | 11.177 |
| 0.85 | 2 | 8.952 | 10.664 |
| 0.80 | 2 | 8.544 | 10.206 |
| 0.80 | 4 | 8.020 | 9.628 |
| 0.75 | 4 | 7.647 | 9.262 |
| 0.70 | 4 | 7.289 | 8.744 |
| 0.65 | 4 | 6.935 | 8.323 |
| 0.60 | 4 | 6.612 | 7.949 |

80% scale meets the median GPU target with a milder compromise. 65% has almost
no p95 margin; 60% provides repeatable headroom. The latter renders the scene at
1152x648 and reflections at 288x162. Three 1200-frame runs produce GPU
median/p95 pairs of 6.612/7.949, 6.667/7.950 and 6.630/7.889 ms. All frames have
GPU attribution, with zero skipped attempts and zero rejected presents. Frame
interval p95 also falls below 8.33 ms (8.096–8.240), but p99 remains
13.32–14.01 ms and maxima 24.24–28.65 ms, with 9–10 long intervals: remaining
CPU publication/session stalls still fail the complete pacing gate.

Reproduce this quality setting with:

```bash
./iridius-bench balmora --resource-mode streaming --extent 1920x1080 \
  --present-mode mailbox --render-scale 0.6 --reflection-divisor 4
```

These new benchmark controls explicitly record requested quality and actual
render-target log metadata. Regression budgets require the same quality settings;
changing quality requires its own calibration. Historical reports without quality
metadata are treated as native scale with divisor 2. Do not recalibrate the native
budget to substitute reduced-quality evidence for native rendering.

Matched mid-route captures show softer terrain/building detail and loss of some
thin distant foliage at 60% scale. Static captures do not establish moving-view
reconstruction quality or reflection stability. Captures remain local under
`/tmp/perf001-gpu-quality-visual/`. Sweep evidence is under
`/tmp/perf001-gpu-quality-sweep/`, with two additional 60% repetitions and binary/
route fingerprints under `/tmp/perf001-gpu-120hz-quality/`.

All 25 reporter tests pass, including quality validation and calibration mismatch
rejection. The reduced-resolution synthetic Vulkan fixture passes Khronos
validation with zero VUIDs (`/tmp/perf001-gpu-quality-vulkan.log`). GPU budget is
achieved for this explicit reduced-quality configuration; PERF-001 stays Partial
because CPU tails, reference-hardware enforcement and displayed cadence remain.


### Remaining CPU stall fixes (2026-10-05)

Follow-up attribution separated two causes. Cell upload still traversed packed
indices for draw bounds and extracted GI triangles/texture albedo on the frame
thread, taking 4–6 ms. The apparent session spike was actor wandering: a
controller stage took 15–20 ms while runtime intents/synchronization each took
less than 0.2 ms. Opt-in `ODAI_STREAMING_DIAGNOSTICS` now separates controller
stages and session living/combat/animation/physics/script work.

Cell workers now prepare bounds and GI source geometry alongside vertex encodings
and texture keys. Publication consumes triangle storage, assigns the live chunk
identity and retains immutable blocks for the existing occupancy worker. GI
blocker/albedo policy, eviction and re-entry are preserved. Scene overrides discard
prepared products; unpacked scene uploads rebuild their preparation after packing.
This reduces the measured bounds/GI/RT publication tail to about 0.14–0.16 ms.

Generated navigation local nearest-point and wandering queries previously scanned
all resident nodes. They now use the worker-prepared sorted node order to select
only the requested X range, retaining exact distances, multi-storey scoring,
capacity/collision rules, node order and stable tie-breaking. The diagnostic
navigation run has no controller stages over 3 ms. No simulation ticks are skipped
and no actors are removed to achieve this. Schedule anchor candidates are indexed
by kind without changing global reservations, and identical gameplay-cell upserts
avoid a redundant rebuild. Temporary owned streamed-cell CPU payloads are retired
on workers after callbacks finish; GPU resource ownership stays with the renderer.

Three final uninstrumented streaming runs at the previously measured explicit
60% temporal scene scale / reflection divisor 4 retain 1080p output:

| Run | Interval median ms | p95 ms | p99 ms | Maximum ms | >16.67 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 6.693 | 8.102 | 9.407 | 19.951 | 3 |
| 1 | 6.669 | 8.120 | 9.640 | 19.322 | 2 |
| 2 | 6.699 | 8.080 | 9.599 | 18.742 | 3 |

GPU median remains 6.616–6.649 ms and p95 7.904–7.918 ms. All 1200 frames per
run have GPU attribution, with zero skipped attempts and rejected presents.
Interval median, p95, p99 and the 3 ms jitter limit now pass in all three runs;
maximum and zero-long-interval requirements still fail. Compared with the same
quality configuration before this follow-up, p99 drops from 13.32–14.01 ms to
9.41–9.64 ms, and long intervals drop from 9–10 to 2–3. A single native-1080p
control has median 10.848, p99 13.845, maximum 17.965 ms and two long intervals:
CPU improvements do not rely on the image-quality reduction.

Remaining long frames are large cell uploads and gameplay publication: measured
upload calls can take 6–8 ms and callbacks 6–8 ms, including roughly 4 ms gameplay
schedule upserts. Worker retirement alone does not eliminate these tails. Next
work must subdivide GPU upload/publication while keeping render, collision and
runtime residency coherent, or prepare/version the complete schedule update ahead
of publication. PERF-001 remains Partial; this is not evidence of zero stalls.

Verification: optimized build succeeds; 66/66 CTest and 25/25 reporter tests pass.
Projection tests compare bounded queries with a full scan over negative coordinates,
multi-storey nodes, missing ranges and eviction. Gameplay upsert tests preserve
schedules for identical input and match fresh compilation for changed input.
The Vulkan GI fixture now exercises prepared streamed geometry through added,
moved, evicted and re-entered GI fields; it passes Khronos validation with zero
VUIDs. Logs are `/tmp/perf001-cpu-complete-*.log`. Final timing data and binary/
route fingerprints are `/tmp/perf001-cpu-retirement-final/`; diagnostic attribution
is under `/tmp/perf001-cpu-{geometry,controller,navigation}-diagnostic/`.


### Large-cell upload and gameplay publication (2026-10-05)

Follow-up attribution separated static vertex allocation/conversion from gameplay
publication. Large cells spent about 1–3 ms resizing and filling GPU main/shadow
streams. Complete gameplay installs spent approximately 2.4–3.7 ms compiling
schedules and 0.8–2.1 ms rebuilding resident lookup maps. Sidecar JSON I/O also
ran in the publication callback. This work can be prepared or indexed without
splitting collision/runtime/render residency across different frames.

Cell workers now allocate and fill the GPU main/shadow vertex streams using
unchanged 76/36-byte layouts. Publication moves those buffers, remaps texture and
material slots on the device-owning thread, then stages the upload through the
existing upload path. The synchronous fallback remains for unprepared/modified
scenes. Shader layouts, imported-scene serialization and geometry are unchanged.
Workers never allocate GPU residency slots.

After TES3 content is configured, future cell workers capture its immutable owner
and content fingerprint and prepare gameplay sidecars alongside collision and
navigation. Cache reads, compilation and cache writes happen on workers. The
publication callback adopts a payload only when its fingerprint and exterior
coordinates match the current session/cell. Startup, interiors and invalidated
payloads retain the existing fallback. Runtime anchor binding, complete schedule
selection and residency publication remain on their owning thread.

New gameplay cells incrementally update archetype, anchor and physics-policy
maps instead of clearing and reconstructing all resident entries. Appending a
cell preserves the original last-cell duplicate-key precedence. Replacement
still rebuilds the maps because it may remove keys or expose earlier duplicates;
identical upserts do nothing. Schedule selection still compiles against the full
resident catalogue, preserving global capacities and deterministic actor order.
Candidate anchors now retain stable references to reservation vectors rather
than repeatedly searching the RecordKey tree. Anchor kinds sharing one object
still share capacity reservations.

Three final uninstrumented streaming runs at 1080p output, 60% temporal scene
scale and reflection divisor 4 retain MAILBOX, three GPU slots and five swapchain
images, with 1200 attributed frames, zero skipped attempts and rejected presents:

| Run | Interval median ms | p95 ms | p99 ms | Maximum ms | >16.67 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 6.748 | 8.300 | 9.677 | 15.017 | 0 |
| 1 | 6.707 | 8.206 | 8.875 | 17.553 | 1 |
| 2 | 6.740 | 8.152 | 8.837 | 17.017 | 1 |

GPU medians are 6.643–6.669 ms; p95 is 7.931–8.055 ms. Measured gameplay sidecar
I/O on the frame thread is zero throughout these runs. Maximum chunk upload
calls are 6.28–7.05 ms and maximum residency callbacks are 5.64–6.50 ms, reduced
from earlier roughly 8 ms uploads and 7–8 ms callbacks. These remain atomic
publication calls, not a claim that arbitrarily large cells have a hard time cap.

Run 0 passes all local pacing limits. Runs 1 and 2 fail only maximum/long-interval
requirements. Their remaining long intervals occur on the following actor-upload
frame, with no chunk upload or gameplay upsert in that frame (run 1 frame 959).
Thus PERF-001 remains Partial; zero routine stalls across every repetition,
reference-hardware enforcement and displayed-cadence evidence are still required.
Earlier experimental trials with occasional larger tails are retained locally
under `/tmp/perf001-large-publication-{trial,final}/` and are superseded by final
reservation-index measurements under `/tmp/perf001-large-publication-accepted/`.

Verification: optimized build succeeds; 66/66 CTest and 25/25 reporter tests pass.
New coverage checks worker vertex/shadow positions, material flags, packed normals
and unassigned device slots; append/replacement schedules match complete fresh
compilation; a same-object Bed/Patrol test verifies shared reservations across
anchor kinds. Prepared-stream/GI fixtures pass native and reduced-extent Khronos
Vulkan validation with zero VUIDs. Logs are
`/tmp/perf001-large-publication-{accepted-ctest,accepted-reporter,native-vulkan,scaled-vulkan}.log`.
Final raw CSVs, configurations and binary/route fingerprints remain local under
`/tmp/perf001-large-publication-accepted/`.


### Actor-upload attribution (2026-10-05)

`ODAI_STREAMING_DIAGNOSTICS=1` now separates actor texture acquisition,
material-slot remapping, mesh-template view construction, mesh upload and
scope cleanup. Slow ticks report actor realization alongside session, actor
pose and streaming costs, with a residual for all other work. Texture upload
reports command setup, acquisition, previous-slot release, submission,
retirement, cache hits and newly staged bytes. New textures of at least 1 MiB
also report staging allocation/data copy, image creation, image view/debug
naming, barrier/copy recording and residency publication/logging. The staging
zone combines allocation, mapping and initial-data copy; it does not distinguish
those individual operations. Diagnostic logs are attribution evidence, not
uninstrumented acceptance measurements.

Four optimized streaming probes retain 1080p output, scene scale 0.6,
reflection divisor 4, MAILBOX and three GPU frame slots. The first
`GuardWhiterunSonsJail` upload brings twelve previously nonresident textures,
38,491,568 source bytes, into one tick. Later guards reuse those same textures.
Detailed probes 2 and 3 show:

| Zone | Probe 2 ms | Probe 3 ms |
| --- | ---: | ---: |
| Entire tick | 9.513 | 19.864 |
| Actor realization, including diagnostic logging | 6.998 | 11.329 |
| Actor texture call | 6.581 | 10.447 |
| Texture acquisition within that call | 6.527 | 10.276 |
| Staging allocation/data copy, ten textures >=1 MiB | 5.851 | 8.136 |
| GPU image creation, same ten textures | 0.023 | 0.194 |
| Image views/debug naming, same ten textures | 0.009 | 0.080 |
| Barrier/copy command recording, same ten textures | 0.450 | 1.097 |
| Residency publication/logging, same ten textures | 0.017 | 0.139 |
| Mesh upload | 0.391 | 0.825 |
| Material-slot remapping | 0.020 | 0.031 |
| Temporary cleanup | 0.000181 | 0.000310 |
| Session | 0.281 | 3.291 |
| Streaming | 2.036 | 5.096 |
| Actor pose | 0.179 | 0.093 |
| Other tick work | 0.019 | 0.054 |

Rows are nested, not additive. The ten detailed textures contain 37,748,816
bytes; two smaller textures and key lookup/validation account for the remaining
acquisition work. Texture command submission takes 0.021–0.053 ms. Earlier
probes likewise identify 6.99–8.96 ms texture calls and 0.31–0.70 ms mesh
uploads. Mesh-template assignment constructs views rather than deep copies and
measures below 0.001 ms. Cleanup is not the missing multi-millisecond work.

The next fix should limit newly staged texture bytes per visible frame and
retain pending actor upload progress across frames. Keep the actor unpublished
until its textures and mesh are ready, preserve shared-texture references and
transfer-timeline retirement, and handle a texture larger than the budget via
bounded staging slices or earlier preparation. Reusing staging storage can
address allocation overhead, but these measurements do not yet prove whether
allocation or the data copy dominates the combined staging zone. Counting one
actor per frame alone cannot bound this 38.5 MB burst. Session and streaming
work can coincide with that burst and still require pacing attention.

Verification: optimized build and 66/66 CTest pass; four diagnostic GPU route
runs complete. Evidence remains local under
`/tmp/perf001-actor-upload-attribution/{0,1,2,3}/`, with build/test logs at
`/tmp/perf001-actor-attribution-{build,ctest}.log`. PERF-001 remains Partial;
this change measures the stall and does not claim to eliminate it.


### Incremental actor texture uploads (2026-10-05)

Visible traversal now schedules 2 MiB of newly staged actor textures per call,
retaining the texture cursor and resolved device slots on the actor. The
renderer retains ownership of partial texture references across calls; cached
textures advance without spending the byte budget. Mesh remapping/upload waits
until the complete texture set is acquired. Reused renderer slots are hidden
before replacement begins, preventing old geometry from sampling released
texture slots. Equipment changes reset progress. Startup prewarming retains
its unbounded synchronous path. Staging buffers and command pools still retire
against the existing transfer timeline, without a frame-thread queue wait.

An individual texture larger than 2 MiB progresses alone, followed only by
cached acquisitions. This is a scheduling target, not a strict bound for an
arbitrarily large texture: mip/region staging slices remain a possible follow-up
if such assets cause measurable single-texture stalls. No texture resolution or
asset layout changed. Actor rendering may begin later while its upload batches
finish; runtime activation identity remains available.

In the diagnostic route, the first guard's 38,491,568-byte set spans twelve
batches at frames 957–973. Texture calls range from 0.165 to 0.997 ms; the final
texture batch plus remapping and mesh upload totals 1.043 ms. This replaces the
previous single 6.58–10.45 ms texture call. Later guards reuse the completed set
in 0.066–0.081 ms texture calls. Raw evidence is
`/tmp/perf001-actor-budget-diagnostic/0/`.

Three uninstrumented optimized 1080p-output streaming runs retain scene scale
0.6, reflection divisor 4, MAILBOX and three GPU slots:

| Run | Interval median ms | p95 ms | p99 ms | Maximum ms | >16.67 ms | GPU median ms | GPU p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7.578 | 10.102 | 11.872 | 16.511 | 0 | 7.269 | 9.424 |
| 1 | 7.807 | 10.045 | 11.305 | 16.726 | 1 | 7.395 | 9.518 |
| 2 | 10.985 | 16.675 | 20.001 | 52.380 | 61 | 10.484 | 15.429 |

These runs do not pass the full pacing gate. GPU timings are higher than the
previous attribution runs, including before the first large actor upload;
this measurement does not establish the cause of that variation. The targeted
actor burst is reduced, while total frame pacing still requires repeatable GPU
budget compliance and remaining streaming tails to be resolved. Evidence is
`/tmp/perf001-actor-budget-accepted/{0,1,2}/`. PERF-001 stays Partial.

Verification: optimized build and 66/66 CTest pass. The Vulkan smoke covers
continuation, free cached acquisitions, oversized-texture progress, restarting
a completed set, interrupting a partial set and replacing its references. Native
Khronos validation passes with zero VUIDs. Bindless tests verify that residency
queries do not acquire references and reflect final release. Logs are
`/tmp/perf001-actor-budget-{build,ctest,vulkan}.log`.


### Matched GPU clocks and power-limit investigation (2026-10-05)

Eleven optimized route controls reproduce a large timing change without changing
renderer code or rebuilding. All use the same RelWithDebInfo `-O2` binary,
Balmora route, 1920x1080 output, scene scale 0.6, reflection divisor 4, MAILBOX,
three GPU slots and five swapchain images. Existing asset and pipeline caches
remain in place; no cache deletion, quality change or power-policy write occurs.
AC remains online and the platform profile remains `balanced` throughout.
The binary SHA-256 is
`edb2df876923b5e1b9e86582b93fa486c400a43afd4a70a837fe9e26e4f83d61`;
the route hash remains
`5343c42723490c66ef824b149efca5a75688af442211a6bd6feddbf4db2ee526`.
Packaged shader hashes recorded during the controls remain unchanged at the end.

The first eight controls alternate streaming and preloaded routes, with automatic
present-completion pacing selected **enabled**. They are diagnostic controls,
not matches for the earlier acceptance runs that explicitly disabled completion.
Preloading retains more geometry (71 median draws / 3,529,696 triangles versus
36 draws / approximately 2.52 million streaming triangles), so absolute times
between resource modes do not isolate streaming overhead. Repeated preloaded
runs have identical median draw/triangle counts, while GPU median increases
from 9.013 ms to 13.183 ms as sampled median graphics clock falls from 1950 to
1300 MHz. Later preloaded medians remain 13.102–13.171 ms. Streaming medians
likewise rise from 7.428 ms to 10.693–10.826 ms.

Three subsequent streaming controls explicitly disable present completion,
matching the prior actor-budget configuration:

| Run | GPU median ms | GPU p95 ms | Active graphics clock median MHz | PL1 samples / active samples | Interval p99 ms | Interval max ms | >16.67 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7.521 | 9.531 | 1950 | 1 / 45 | 12.363 | 17.605 | 1 |
| 1 | 11.438 | 14.766 | 1300 | 60 / 62 | 17.404 | 20.547 | 23 |
| 2 | 11.105 | 14.444 | 1300 | 59 / 63 | 17.366 | 25.303 | 19 |

Each repetition retains 1200 measured frames, full GPU attribution, zero skipped
attempts and zero rejected presents. Streaming median triangle counts vary by
less than 0.25%, rather than the roughly 50% increase in GPU time. The slower
runs show broad pass increases: main shading median rises from 2.035 ms to
3.083–3.103 ms, TAA from 0.556 ms to about 0.822 ms, and post from 1.289 ms to
1.893–1.923 ms. These changes approximately track the 1950/1300 clock ratio.

A separate sampler reads sysfs every 250 ms during each entire process, including
loading and warmup. Clock/throttle summaries select samples with nonzero graphics
`act_freq`; they are not frame-aligned measurements of the acceptance window.
No sampled graphics thermal-throttle flag is set. PL1 flags and reduced active
clocks strongly support sustained power limiting as a contributor to the
run-to-run slowdown; they do not identify the exact package power allocation,
exclude unsampled transient throttling or prove the historical binary has no
renderer regression. Historical runs lack this telemetry and use a different
binary, so a remaining high-clock difference from the earlier 6.63–6.67 ms
baseline is still unresolved. Automatic completion controls also include three
streaming repetitions with one skipped attempt each; those remain failed evidence.

Next: define and record the reference power policy and sustained operating state,
then compare pass timings under that state. A 1200-frame run that begins at high
clocks is insufficient evidence of sustained GPU headroom. Current `balanced`
PL1-limited streaming cost is about 11.1–11.4 ms median even at the explicit
reduced-quality setting, and high-clock p95 still exceeds 8.33 ms. Preserve the
strict thresholds and native-quality gate; do not calibrate away the slowdown.
All eleven controls fail the existing strict gate. PERF-001 remains Partial;
this investigation changes no rendering or power defaults.

Raw CSVs, logs, per-run reports, sampled telemetry, analysis with strict-gate
failures and reproduction scripts remain local under
`/tmp/perf001-gpu-matched-20261005/` and
`/tmp/perf001-gpu-matched-completion-off-20261005/`. Binary identity is checked
after every repetition; shader identity is checked at the end. No engine code
changed, so this investigation does not claim a new CTest or Vulkan-validation
result; prior incremental-upload verification remains recorded above.


### Sustained balanced/performance controls (2026-10-05)

A reversible system power-profile comparison isolates the large GPU downclock
with the same binary, routes and reduced-quality settings as the controls above.
Present completion is explicitly disabled. Three stationary controls each retain
7200 measured frames after 240 warmup frames; their entire processes last
61–78 seconds. The sequence is balanced, performance, three 1200-frame
performance streaming repetitions, then balanced again. The performance process
and following traversal repetitions provide about 100 seconds of consecutive
GPU load. The system profile is restored to balanced and verified afterward.

The stationary camera retains 54 median draws and 2,424,299 median triangles in
every 1200-frame window. Comparing the final window of each long stationary run:

| Profile/run | GPU median ms | GPU p95 ms | Sampled clock median MHz | PL1 samples / active samples | Interval p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial balanced | 11.133 | 14.554 | 1300 | 48 / 54 | 17.105 |
| Performance | 7.450 | 8.984 | 1950 | 0 / 37 | 9.867 |
| Return to balanced | 11.183 | 14.097 | 1350 | 55 / 55 | 16.006 |

Initial balanced holds 1950 MHz through its first five windows, then reports PL1
and lower clocks. Performance holds 1950 MHz in all six windows with no sampled
PL1 flag. Returning to balanced reproduces PL1 and the downclock in its latter
windows. This reversal supports the platform power policy as a cause of the
large run-to-run slowdown, rather than a code change between those repetitions.
No sampled graphics thermal-throttle flag is set. The powercap interface reports
a 55.968-second package long-term averaging window, consistent with delayed
limiting, but reports the same 30 W long-term constraint in both policies. Energy
counters are unreadable by this user. Do not infer actual wattage or the firmware's
internal policy from these reported constraints.

The three performance streaming repetitions retain full GPU attribution and zero
skipped attempts/rejected presents:

| Run | GPU median ms | GPU p95 ms | Interval p95 ms | Interval p99 ms | Interval max ms | >16.67 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7.470 | 9.288 | 9.964 | 11.345 | 16.107 | 0 |
| 1 | 7.549 | 9.495 | 10.129 | 11.550 | 17.909 | 1 |
| 2 | 7.532 | 9.493 | 10.102 | 11.540 | 17.006 | 1 |

Each has sampled clock median 1950 MHz and zero sampled PL1 flags. These controls
restore repeatability, not 120 Hz acceptance: all fail the strict gate. Native
quality remains a separate unmet gate. Even the stationary performance control
misses the 8.33 ms p95 threshold, so traversal publication is not the sole
remaining cost. Under controlled performance policy, main shading median is
2.024–2.052 ms versus 1.833 ms in the historical reduced-quality baseline;
main/shadow/prepass/reflection/TAA tails also increase, while post median/p95
remain close to that baseline. Historical power/clock metadata is unavailable,
so those differences do not yet isolate a renderer regression or a specific
GPU scheduling mechanism. Next attribution should retain this explicit AC /
performance diagnostic policy, sustained conditioning, and per-pass evidence;
do not compare a short boost-only run against a power-limited run or relax gates.

The reporter now fingerprints platform profile, CPU governor/energy preference
and mains online state. It rejects a differing end snapshot before publishing a
run report; hardware-budget equality rejects comparisons across these policies.
Missing sysfs support is explicit. Boundary snapshots cannot establish sustained
clocks or catch a transient policy switch that returns before exit. Existing
saved reports remain readable, while new reports require power-aware local
budgets. No committed budget or runtime default changes.

Verification: 29/29 reporter tests and the focused optimized CTest pass. Tests
cover policy/AC fingerprinting, unavailable sysfs, mismatched-policy budget
rejection and an in-run policy transition with raw-log retention. An additional
real-data streaming check records performance governors/preferences and AC online
in the new hardware identity, then restores balanced; GPU median/p95 are
7.552/9.571 ms and its strict gate also fails. This is a reporter change, not a
new renderer optimization or full-suite verification. All seven GPU controls
fail the strict gate; PERF-001 remains Partial.

Evidence, raw frame distributions, coarse latest-CSV-frame telemetry, powercap
samples, service state/restoration and scripts remain local under
`/tmp/perf001-sustained-policy-20261005/`. Sampler frame hints identify the latest
flushed CSV record, not exact GPU execution timestamps. The package-constraint
sampler starts partway through the performance stationary run. Binary/route and
packaged shader hashes remain unchanged throughout; the reporter's source change
occurs only before the final metadata check.


### Finer static-shape visibility and native Balmora population (2026-10-05)

Static source shapes now keep individual renderer bounds until visibility is
resolved. Worker geometry preparation computes those transient bounds; cooked
scene/chunk layouts do not change. Main, mirrored reflection and each updated
shadow cascade test their own view, preserving the existing margins. Surviving
adjacent ranges still merge into indirect commands with the existing alpha,
sidedness and LOD state. This avoids merging unrelated shapes into one large
bound before determining whether they are visible.

Precomputed homogeneous clip planes reduce the CPU cost of checking every shape.
Boxes crossing/behind the eye fall back to the existing corner test, with
conservative numerical tolerance at plane edges. Terrain/tessellation, rigid
animation, vegetation LOD and wind/grass-deformed shapes retain page visibility;
malformed/non-finite shape geometry likewise disables fine rejection. The local
`ODAI_DEBUG_NO_IMPORTED_FINE_CULL=1` control disables only the finer checks.

At the user's request, automatic Skyrim guard injection into Balmora is removed,
including template preparation, publication, retention and the unused bridge-guard
loader. Native TES3 actor preparation/residency remains. Previous guard-populated
runs are historical workloads and are not direct before/after evidence for the
new population. Preliminary guard-populated culling controls were stopped and
remain separately under `/tmp/perf001-fine-culling-matched-20261005/`.

Final matched controls all use the guard-free scene, the same optimized binary
`689ef29f4aaa3b43fa828b080ecd969607552b37f3ebbe67645d12d4d7cacc3e`,
AC/performance policy, MAILBOX, three GPU slots, five images, disabled present
completion, unchanged caches and the same route. An initial 7200-frame stationary
control conditions the GPU before the short comparisons. Power profiles are
restored to balanced after each experiment. No rendering quality setting changes
between enabled/disabled controls.

At 1920x1080 output, scale 0.6 and reflection divisor 4, the stationary pair drops
median submitted triangles from 2,341,059 to 1,395,242 (40.4%), GPU median from
6.522 to 5.916 ms, and GPU p95 from 7.181 to 6.642 ms. CPU render-work median
rises from 1.306 to 1.507 ms, about 0.2 ms rather than the preliminary corner-test
implementation's approximately 1 ms overhead. The guard-free streaming controls
are interleaved disabled/enabled/enabled/disabled/disabled/enabled:

| Fine culling/run | GPU median ms | GPU p95 ms | Interval p95 ms | Interval p99 ms | Interval max ms | >16.67 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Disabled 0 | 6.687 | 7.990 | 8.465 | 10.252 | 17.946 | 2 |
| Enabled 0 | 6.023 | 7.307 | 7.816 | 10.965 | 14.632 | 0 |
| Enabled 1 | 6.038 | 7.360 | 7.850 | 8.908 | 14.399 | 0 |
| Disabled 1 | 6.681 | 7.985 | 8.411 | 10.523 | 18.487 | 1 |
| Disabled 2 | 6.674 | 7.999 | 8.494 | 10.444 | 19.227 | 1 |
| Enabled 2 | 6.066 | 7.469 | 7.780 | 10.923 | 14.730 | 0 |

Streaming median submitted triangles fall from 2,523,086 to 1,655,124–1,655,512,
about 34.4%. GPU median improves by about 9–10%. All enabled repetitions meet
p95 and maximum limits, but two still fail interval p99 and p99-minus-median;
only enabled run 1 passes the complete local strict gate. CPU streaming/session
tails therefore remain. All runs retain complete GPU attribution, with no skipped
attempts or rejected presents. These are reduced-quality results.

A separate single native-1080p pair (scale 1, reflection divisor 2) reduces GPU
median/p95 from 10.752/12.962 to 10.244/12.391 ms and submitted triangles from
2,523,086 to 1,659,058. This confirms a native-quality benefit in this pair, not
repeatable native 120 Hz acceptance; both runs fail the strict gate. Native GPU
cost, reference-hardware enforcement and displayed cadence remain outstanding.

Stationary city captures visually retain buildings, bridges and water; their
native NPC positions/poses differ, so they are not pixel-identical goldens. Native
traversal endpoint captures differ by at most one RGB code value, but that endpoint
looks at ground and is only limited visual evidence. Synthetic reflection-sidedness,
local-light and off-screen GI fixtures remain the view-correctness regressions.

Verification: optimized build, 66/66 CTest and Khronos Vulkan smoke pass with zero
VUIDs. New policy coverage verifies separate worker bounds, invalid index/range and
non-finite fallback, conservative wind/grass handling, visible-page/hidden-shape
rejection, independent reflection/shadow views, and 6000 prepared-plane/corner-test
comparisons across view types and margins. Final diff passes whitespace checks.
PERF-001 remains Partial; no threshold, committed budget or quality default changes.

Raw frames, per-pass distributions, reports, screenshots, coarse frame-hinted
clock/throttle telemetry, binary/route/shader fingerprints and scripts stay local
under `/tmp/perf001-fine-culling-no-guards-20261005/` and
`/tmp/perf001-fine-culling-native-no-guards-20261005/`. Validation logs are
`/tmp/perf001-fine-culling-final-{build,ctest,vulkan}.log`. Final logs contain no
Skyrim guard publication. The earlier approval-review timeout did not launch a
validation process; a later successful launch uses normal installed layer discovery.


### Streamed-cell upload continuation verification (2026-10-05)

The renderer's existing upload routine now yields between texture, vertex, draw
and geometry-transfer batches under the shared foreground allowance. Cancellation
and scene-replacement guards preserve ownership across suspension. The optimized
build, 66/66 CTest, 30/30 reporter tests and standalone Khronos validation pass,
including synthetic continuation checks for all five games. See
[PERF-003](PERF-003-budgeted-foreground-publication.md#streamed-renderer-continuation--2026-10-05)
for the implementation limits and raw evidence.

Three current-binary streaming diagnostics at 1920x1080 output, scene scale 0.6
and reflection divisor 4 select MAILBOX with five images and three GPU slots.
Interval median is 7.30–7.55 ms, p95 10.11–10.17 ms, p99 11.44–11.58 ms and
maximum 15.42–28.42 ms; long-frame counts are 1/0/0. All runs fail the full gate.
Publication p99 remains 3.53–4.07 ms, with cell activation slices reaching
5.27–6.20 ms and one 22.71 ms geometry slice. GPU median/p95 are 6.77–6.90 /
8.71–8.86 ms. Full GPU attribution and zero skipped/rejected presents are retained.
Balanced power policy and lack of matched conditioning limit comparison with
prior performance-policy controls. These reduced-quality integration diagnostics
do not establish an improvement or native-quality acceptance. PERF-001 remains
Partial; callback/mesh publication tails, native GPU cost, reference-host gates
and displayed cadence remain open. Evidence: `/tmp/perf001-resume-streaming/`.


### Animated actor removal control (2026-10-05)

At the user's request, `ODAI_DEBUG_NO_TES3_ANIMATED_ACTORS=1` skips the TES3
animated NPC/creature population before preparation, mesh/texture publication,
controller registration and animation. Later residency refreshes obey the same
control. Authored runtime CELL records and ordinary static/gameplay/collision
publication remain, so this isolates the animated population rather than deleting
NPC records from the world. The default population remains enabled.

A first interleaved balanced-policy comparison had broad GPU slowdown during the
actor-free runs (GPU median 9.39–10.04 ms versus the first actor-enabled run's
6.60 ms). It therefore cannot attribute that slowdown to removal or establish an
actor performance improvement. Its actor-free runs nevertheless retain 7.35–9.07 ms
activation slices. Evidence stays separately in `/tmp/perf001-actor-control/`.

The controlled repeat settles AC/performance settings, retains a 7200-frame route
conditioning run separately, then measures on/off/off/on/on/off with 1200 frames
per run. All use one optimized binary (SHA-256 in `runs.json`), unchanged caches,
the same streaming route, 1920x1080 output, scale 0.6, reflection divisor 4,
MAILBOX, five images, three GPU slots and disabled presentation completion.
The reporter verifies no power-policy changes within each accepted run; balanced
is restored afterward. A rejected earlier conditioning attempt experienced a
policy transition and is excluded, with its raw evidence retained under
`/tmp/perf001-actor-control-performance/`.

| Animated actors/run | Interval median ms | p95 ms | p99 ms | Max ms | GPU median ms | Maximum cell activation slice ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| On 0 | 7.105 | 8.761 | 9.906 | 14.006 | 6.600 | 5.814 |
| Off 0 | 6.960 | 8.743 | 9.797 | 11.625 | 6.592 | 5.731 |
| Off 1 | 6.990 | 8.641 | 9.613 | 11.954 | 6.610 | 4.917 |
| On 1 | 7.116 | 8.767 | 9.904 | 14.869 | 6.600 | 6.151 |
| On 2 | 6.997 | 8.830 | 9.789 | 10.838 | 6.604 | 3.808 |
| Off 2 | 6.955 | 8.739 | 9.960 | 12.904 | 6.626 | 5.192 |

Every actor-free measured frame has zero actor tick time; actor upload stages and
GPU skinning samples are absent, and no TES3 actor residency assembly is logged.
All six runs retain full GPU attribution, zero skipped/rejected presents and
zero intervals above 16.67 ms. All six still fail the 8.33 ms p95 limit.
Animated population removal slightly reduces typical CPU/frame cost, but GPU
medians overlap and cell activation slices remain about 5 ms without actors.
This rules out animated actors as the sole source and does not support treating
actor mesh publication as the dominant remaining stall. Gameplay/collision
activation and final cell publication remain the next investigation targets;
this experiment does not isolate the internal activation callback costs or prove
displayed cadence/native-quality acceptance. PERF-001 remains Partial.

Verification: optimized build, 66/66 CTest and 30/30 reporter tests pass; the
real-data off controls verify successful removal. Full raw CSV, runtime logs,
endpoint capture checks, fingerprints, accepted reports and per-stage comparison are
local under `/tmp/perf001-actor-control-performance-stable/`. Build/test logs:
`/tmp/perf001-actor-control-{build,ctest}.log`.


### Cell activation telemetry and schedule overlap optimization (2026-10-05)

The actor-removal traces already attribute large activation frames to gameplay
upsert (about 3.2–3.6 ms) and lightweight collision (0.8–1.9 ms), while Jolt
installation is only about 0.02–0.04 ms. The new optional activation extension
separates schedule collection/sorting, reservation resolution, gameplay index
updates, residency refresh and doors, with candidate/reservation/instance counts
and callback outlier frames. See HARNESS-005 for its nested timing contract.

Schedule reservation overlap formerly scanned up to 1440 minute samples for each
check. It now intersects at most two half-open ranges per daily interval.
Equal endpoints retain all-day meaning; midnight wrapping, touching endpoints
and out-of-day inputs preserve the historical semantics. An independent scan
oracle checks 8192 edge/random interval pairs. Full schedule behavior remains
covered by living-world tests, including duplicate identities, capacity sharing,
replacement and persistence. `ODAI_DEBUG_SCHEDULE_MINUTE_SCAN=1` is a diagnostic
control for the previous overlap calculation; the default uses interval checks.
Global schedule recompilation, actor sorting, anchor scoring and reservation
precedence remain unchanged. No cache/save layouts or activation ordering change.

Matched optimized streaming controls use one binary, AC/performance policy settled
before a separate 7200-frame conditioning run, then fast/scan/scan/fast/fast/scan
with 1200 measured frames each. Animated actors are enabled in every run.
Output is 1920x1080, scene scale 0.6, reflection divisor 4, MAILBOX, five images,
three GPU slots and disabled presentation completion. Balanced is restored.
Each corresponding pair processes the same 15 activated cells, 1769 source
instances and candidate/reservation counts: pairs 0/1 have 205153/18883 checks;
pair 2 has 205150/18934. All retain complete GPU attribution, no skipped/rejected
presents and no intervals above 16.67 ms.

The activation statistics below use only frames with a recorded cell arrival;
full pacing statistics retain all measured frames and raw outliers.

| Overlap/run | Activation median ms | Activation max ms | Schedule resolve max ms | Interval p95 ms | Interval p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast 0 | 2.792 | 4.230 | 0.488 | 8.779 | 10.244 |
| Scan 0 | 4.557 | 6.006 | 2.381 | 8.942 | 10.102 |
| Scan 1 | 4.127 | 5.809 | 2.255 | 8.870 | 9.898 |
| Fast 1 | 2.272 | 4.405 | 0.483 | 8.983 | 10.219 |
| Fast 2 | 2.202 | 4.328 | 0.537 | 8.715 | 9.762 |
| Scan 2 | 3.530 | 5.234 | 2.225 | 8.974 | 10.104 |

This reduces schedule resolution and activation cost in each matched pair but
does not establish a consistent improvement in full frame pacing. Every run still
fails interval p95. Optimized callback peaks remain 4.23–4.41 ms, above the shared
publication allowance. Remaining optimized activation costs include lightweight
collision peaks of 1.97–2.30 ms and schedule gather/sort peaks of 0.97–0.98 ms;
index updates stay below 0.075 ms. Resumable/worker collision preparation and
schedule collection are the next measured targets. Native-quality throughput,
reference-host enforcement and displayed cadence remain outstanding; PERF-001
and PERF-003 stay Partial.

Verification: optimized build, 66/66 CTest, 31/31 reporter tests and standalone
Khronos Vulkan validation pass with no VUIDs. The legacy-control living-world
executable also passes. New tests cover overlap equivalence and optional activation
telemetry validation, integer counters and frame attribution. Raw frames, runtime
logs, binary/power/presentation identity, reports and activation-only comparisons
remain local under `/tmp/perf001-activation-controls/`; endpoint capture is checked
then discarded. Logs: `/tmp/perf001-activation-{build,final-build,ctest,vulkan}.log`.


### Rendering headroom experiment: vectorized visibility

The requested 1 ms rendering recovery is not established. Opt-in CPU checkpoints
identify main, shadow and reflected-view visibility as avoidable CPU work. The
renderer now reuses precomputed clip planes for page bounds and evaluates six
shape/page planes together on AVX2 builds, with a scalar early-rejection fallback.
Eye-crossing boxes retain the homogeneous corner test; invalid/overflow inputs
retain conservative handling and borderline bounds retain the existing epsilon.
No render scale, reflection resolution, shadow quality or serialization changes.
`ODAI_DEBUG_FULL_CLIP_PLANES=1` selects the prior page-corner/shape-plane path.

One optimized binary, settled AC/performance policy, separate 7200-frame
conditioning and six alternating 1200-frame streaming runs use the same Balmora
route, actors enabled, 1920x1080 output, 0.6 scene scale, reflection divisor 4,
MAILBOX/five images/three GPU slots, presentation completion disabled. Balanced
is restored afterward. CPU stage profiling is disabled in these runs.

| Run | Residual render CPU median ms | Residual render CPU p95 ms | Interval p95 ms | GPU p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Prior 0 | 1.376 | 2.810 | 8.785 | 8.264 |
| Vectorized 0 | 1.311 | 2.663 | 8.855 | 8.209 |
| Vectorized 1 | 1.225 | 2.531 | 8.819 | 8.170 |
| Prior 1 | 2.029 | 3.062 | 8.833 | 8.100 |
| Prior 2 | 1.317 | 2.865 | 8.894 | 8.252 |
| Vectorized 2 | 1.374 | 2.624 | 8.826 | 8.075 |

Residual CPU p95 falls by 0.146–0.531 ms across corresponding pairs, but the
median is not consistently lower and interval p95 has no consistent gain.
Separate sampled CPU profiles show main visibility median 0.295 to 0.265 ms,
shadow visibility 0.370 to 0.192 ms and reflection visibility 0.131 to 0.089 ms:
roughly 0.25 ms less visibility work, not 1 ms of full-frame headroom. Runtime
streaming is asynchronous, so draw/arrival counts are not an exact replay.
PERF-001 remains Partial and every vectorized run still fails the 8.33 ms p95
gate. GPU throughput remains the main target: main-pass p95 is about 3 ms,
shadow about 2.1–2.2 ms, temporal resolve about 1.4 ms and post about 1.36 ms.
These pass percentiles cannot be added to predict a frame percentile.

`ODAI_RENDER_CPU_PROFILE=1` records fixed-storage CPU stage checkpoints and emits
one `[render-cpu]` line every 16 attempts, tagged with attempt/submission IDs.
Sampled logs are diagnostic, never acceptance evidence. A temporary diagnostic
probe retained whole-frame timestamps while omitting pass queries. Earlier
matched controls found no reliable gain from this; the probe is removed and all
pass telemetry stays enabled. Scalar-only page/plane
experiments likewise did not establish a pacing improvement.

Verification: optimized build, 66/66 CTest and 31/31 reporter tests pass. Policy
coverage includes 6000 view/margin cases, 10000 arbitrary-matrix cases, overflow
scales and invalid matrices; standalone scalar and AVX2/FMA oracle comparisons
also pass. Local evidence lives under `/tmp/perf001-simd-plane-controls/`, with
prior experiments in `/tmp/perf001-{render-headroom,page-plane}-controls/`.
Build/test logs: `/tmp/perf001-simd-final-{build,ctest}.log` and
`/tmp/perf001-simd-reporter.log`. Standalone Khronos Vulkan validation passes
with no VUIDs (`/tmp/perf001-simd-vulkan.log`). The temporary timestamp-suppression
probe was incompatible with smoke assertions requiring pass samples and is not
retained. Its removal preserves the timed runs' default behavior. The final cleanup build
and Vulkan validation also pass (`/tmp/perf001-simd-cleanup-{build,vulkan}.log`).


### Native-resolution lighting quality and disabled-GI preparation

The user now permits lighting/shadow/AA quality trades while requesting native
scene resolution to reduce aliasing. `--quality high|balanced|low` (or
`ODAI_QUALITY`) supplies named startup defaults; explicit per-setting overrides
win. All retain scale 1 and TAA, with no MSAA. High uses GI, XeGTAO, 2048 maps
and half-resolution reflections. Balanced disables GI, keeps XeGTAO and the
2048 near map, reduces far maps to 1024 and reflections to quarter resolution.
Low additionally disables AO, reduces far maps to 512 and limits shadows to
12000 world units. These quality trades do not establish equivalent-quality
renderer optimization or relax the 120 Hz acceptance criteria.

Initial native-1080p controls with reflection divisor 4 find GPU median
10.015–10.129 ms at baseline, 8.677–8.728 ms with balanced lighting, and
7.357–7.401 ms with low lighting. However, disabling GI exposes recurring CPU
render-work stalls and raises interval p95 to 14.586–16.045 ms. Subsequent
named-preset controls reproduce this. Sampled CPU profiling locates 4.59–8.68 ms
spikes in camera/resource/GI preparation rather than pass recording.

The cause is a missing request gate: GI occupancy preparation used scene
eligibility alone, while publication/dispatch already required GI to be enabled.
With GI disabled, no initial occupancy grid could publish, so camera movement
repeatedly ran synchronous startup preparation. `voxelGiSceneEnabled` now also
requires `m_voxelGiRequested`, preventing that work. A preparation counter makes
synchronous builds and worker requests observable. The Vulkan regression moves
the camera with GI disabled before first publication, requires zero new
preparations, then re-enables GI and verifies normal preparation and the existing
linear bounce/blocker/eviction fixtures. Serialized scene layouts are unchanged.

The reporter stores runtime effective settings in
`render_quality.preset_settings`; changing GI/AA/shadow settings invalidates a
calibration even if scene/reflection resolution is unchanged. Tests cover preset
identity/missing-runtime rejection and lighting-only calibration mismatches.

Verification: optimized build, 66/66 CTest, 33/33 reporter tests, and standalone
Khronos Vulkan validation pass with no VUIDs. Logs:
`/tmp/perf001-native-gi-gate-{build,ctest,vulkan}.log`,
`/tmp/perf001-native-final-reporter.log`. Initial raw evidence is local under
`/tmp/perf001-native-{quality,presets}-controls/`. All power-profile changes are
restored; instrumented CPU profiles remain separate from timing acceptance.


Final post-fix controls use one optimized binary on the Intel LNL reference
machine, AC/performance policy settled before a separate 7200-frame high-quality
conditioning run, then high/balanced/low/low/balanced/high/high/balanced/low.
Each has 1200 measured streaming frames, native 1920x1080 scene/output, TAA,
MAILBOX, five images, three GPU slots and disabled presentation completion.
All retain complete GPU attribution and zero skipped/rejected presents. Balanced
power policy is restored. These are full-resolution quality comparisons, not
comparisons against the previous 60% scene-scale runs.

| Preset/run | GPU median ms | GPU p95 ms | Interval p95 ms | Residual render CPU p95 ms | Intervals >16.67 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| High 0 | 10.916 | 13.083 | 13.551 | 2.668 | 2 |
| Balanced 0 | 8.676 | 9.954 | 10.835 | 2.482 | 0 |
| Low 0 | 7.398 | 8.870 | 9.486 | 2.132 | 0 |
| Low 1 | 7.385 | 8.918 | 9.537 | 2.172 | 0 |
| Balanced 1 | 8.678 | 10.017 | 10.821 | 2.411 | 0 |
| High 1 | 10.903 | 13.048 | 13.719 | 2.701 | 0 |
| High 2 | 10.877 | 13.114 | 13.619 | 2.720 | 0 |
| Balanced 2 | 8.613 | 10.017 | 10.916 | 2.444 | 0 |
| Low 2 | 7.317 | 8.786 | 9.523 | 2.344 | 0 |

Balanced recovers GPU median 2.225–2.264 ms in corresponding pairs; low recovers
3.518–3.560 ms. Thus the requested 1 ms GPU saving relative to native high quality
is exceeded, while native pixel count and TAA are preserved. This does **not**
establish 1 ms of margin below the 8.33 ms budget: even low GPU p95 is
8.786–8.918 ms and interval p95 is 9.486–9.537 ms. Every run fails the complete
120 Hz gate; PERF-001 remains Partial. Remaining native-resolution GPU throughput,
activation publication limits, reference-host enforcement and displayed cadence
still require work.

A separate final balanced CPU profile has sampled camera/resource/GI median
0.110 ms and max 1.188 ms, versus pre-fix sampled spikes up to 8.680 ms. It is
excluded from acceptance distributions. Raw CSVs, logs, endpoint captures,
effective settings, binary SHA-256 and power identity remain local under
`/tmp/perf001-native-final-controls/`. The earlier endpoint screenshots occur at
the tour's ground-facing endpoint and do not establish whole-scene visual quality;
separate pinned stationary images are retained under
`/tmp/perf001-native-preset-images/` for visual inspection.


Pinned native-resolution high/balanced/low city captures were visually inspected:
geometry and fine scene detail remain intact, with lighting/contact-shadow changes
in the cheaper presets. Static images do not prove temporal shimmer/ghosting
acceptance. Reduced 1024 and 512 far-shadow configurations also pass the standalone
Khronos Vulkan smoke, including the GI toggle regression, with no VUIDs:
`/tmp/perf001-native-shadow{1024,512}-vulkan.log`.
