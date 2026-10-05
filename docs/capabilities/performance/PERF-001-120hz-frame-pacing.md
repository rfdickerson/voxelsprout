# PERF-001: 120 Hz Frame Pacing

Status: Partial

## Goal

Iridius should provide smooth, consistently paced gameplay at 120 Hz on the project's reference hardware and representative Morrowind workloads.

Performance is defined in terms of frame time and frame-time stability, not average FPS alone.

At 120 Hz, the total frame budget is approximately:

    8.33 ms/frame

Sustained average frame rate must not conceal periodic stalls, microstutter, or frame-pacing instability.

## Reference presentation configuration

PERF-001 assumes MAILBOX presentation on the reference surface, with three GPU
frames in flight. Acceptance runs must explicitly request mailbox and verify
that the runtime selected MAILBOX; a fallback mode is not mailbox acceptance
evidence. Record the actual swapchain image count separately from the GPU frame
slot count (the local driver currently supplies four images).

FIFO remains a diagnostic comparison and a runtime fallback on surfaces without
MAILBOX support. Keep the frame-time and stutter thresholds below unchanged.
Accepted presents and CPU loop intervals do not establish displayed cadence:
MAILBOX can replace queued frames, so displayed 120 Hz cadence still requires
presentation feedback or platform evidence.

Preloaded-route profiling may isolate steady rendering after resources settle,
but must be labeled separately from streaming traversal acceptance. Initial
loading and rehearsal are outside the measured window; later stalls inside that
window remain in the distributions.

## Required Behavior

### PERF-001-A: 120 Hz target

Under the project's defined reference scene and reference hardware configuration, Iridius should sustain a 120 Hz update/render cadence.

Steady-state frame time should normally remain within the 8.33 ms frame budget.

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

- median frame time <= 8.33 ms
- p95 frame time <= 8.33 ms
- p99 frame time <= 10 ms
- no routine frame > 16.67 ms
- p99 - median frame time <= 2 ms

Exceptional events such as initial application startup may be measured separately.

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
- a representative scene satisfies the project's 120 Hz frame budget
- automated verification can detect an intentional frame-time stall
- performance regression thresholds are enforced on suitable reference hardware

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
These are separate WSI waits, not continued command-buffer growth. Their platform
cause still needs verification. Every repetition also exceeds the 2 ms
p99-minus-median jitter limit (2.633, 2.339 and 2.385 ms respectively), so the
strict gate still fails. Streaming/1080p and displayed cadence acceptance remain.

Verification: optimized 66/66 registered CTest tests and 22 reporter tests pass.
The standalone Vulkan smoke passes with Khronos validation and directly counts
loader allocation calls: 64 submitted steady frames allocate zero command
buffers. This regression catches a return to per-frame allocation. `xvfb-run`
is unavailable locally, so this GPU smoke is run separately from CTest.
Local measurement evidence and fingerprints: `/tmp/perf001-command-reuse-trial/`;
diagnostic evidence: `/tmp/perf001-command-reuse-diagnostic/`; verification logs:
`/tmp/perf001-command-reuse-{ctest,vulkan,reporter-tests}.log`.
PERF-001 remains Partial.
