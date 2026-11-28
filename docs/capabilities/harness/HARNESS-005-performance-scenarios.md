# HARNESS-005: Performance scenarios

Status: Implemented

## Goal

Make performance a repeatable local regression gate. `./iridius-bench balmora`
runs an optimized, fixed-route Morrowind traversal and emits machine-readable
measurements and an actionable budget verdict.

## Required behavior

- A versioned route, fixed framebuffer extent, simulation step, warmup and
  measured frame count define the scenario.
- Collect CPU work time and wall frame interval, GPU timestamp duration, draw
  calls, triangle count, peak process RSS, and CPU heap allocation calls per
  frame. Report median and p95 for frame time metrics.
- Run allocation counting separately from timing so its overhead cannot change
  the CPU/GPU result. Include allocations from all engine threads.
- Keep raw samples, a JSON report, route/build/hardware metadata, and failures
  for audit. Fail closed on missing samples or different hardware/resolution.
- Store a baseline and budgets in Git. The CLI exits nonzero and prints current,
  baseline, budget, and regression percent when a budget is exceeded.
- CI exercises parser and budget behavior with synthetic fixtures. Shared CI
  runners must not use their variable GPUs for the performance gate. Retail
  game data remains local and never enters the repository.

## Use

Build `linux-vcpkg-relwithdebinfo`, then run `./iridius-bench balmora` from the
repository root. The command uses the locally installed Morrowind data by
default; `--data` selects another installation. `--output` retains raw CSVs,
runtime logs, and the JSON report in a chosen directory. `--report <report.json>`
checks a saved report against a budget without replaying the route.

For native 1080p, use `--extent 1920x1080` and a separate `--budget` path.
The framebuffer, render extent and render scale are checked; the existing
768x432 calibration is not reused for 1080p. New reports retain each timing
repetition and the strict 90 Hz milestone gate requires every repetition to pass.

`balmora-cell` is a separate resident-cell scenario with a versioned canal-district
route inside exterior cell (-3,-2). It permits initial asset loading and the
same warm-up before measurement; streaming remains enabled. Use a separate
local budget, for example `./iridius-bench balmora-cell --extent 1920x1080
--budget /tmp/balmora-cell.json --calibrate`. This scenario does not replace
cross-cell `balmora` traversal acceptance for PERF-001.

`balmora-stationary` holds the initial pose of `balmora-cell` for a resident
presentation control. `--present-mode fifo` or `--present-mode mailbox` selects
a requested diagnostic mode; the runtime logs the supported and actual modes.
`--present-completion enabled|disabled` compares capability-gated presentation
completion pacing; `automatic` leaves the runtime default in place.
New run records and reports retain WSI/session, monitor inventory, surface modes, presentation-completion capability state,
and swapchain image count. New hardware fingerprints also include the environment,
monitors and image count, so display changes invalidate a newly calibrated budget.
Old saved reports remain readable; rerunning with the new runtime requires a new
local calibration. Window-to-output association and VRR remain explicitly
unavailable where GLFW cannot establish them. Monitor inventory alone does not
pin the output used by a window.

New hardware fingerprints also record the Linux platform power profile, per-CPU
governor/energy preference and mains online state. Start/end snapshots must match;
a policy change invalidates the run, and different policies invalidate calibrated
budget comparisons. Unavailable sysfs fields remain explicit null/empty values.
These snapshots do not measure sustained clocks or detect a policy that changes
and returns between snapshots. Use separate clock/throttle telemetry and sustained
conditioning for performance investigations. Older budgets require a new local
power-aware calibration; the PERF-001 absolute thresholds remain unchanged.

`ODAI_PRESENT_DIAGNOSTICS=1` enables submission-keyed logs for GI occupancy CPU
work, queue submission and existing waits on expensive render frames. Application
`pacing-loop` logs also expose poll, UI, tick, audio and render durations when the
loop exceeds 25 ms; `eventDispatchMs` isolates `glfwPollEvents` from other input
sampling in the poll zone. These logs
are investigative and disabled by the benchmark's normal acceptance environment.
They do not provide actual display timestamps or count replaced mailbox images.

The scenario warms up for 240 frames, then measures 1200 route frames at
768x432. Three normal runs determine timing and RSS; three separate runs with a
glibc allocator interposer determine allocation p95 across engine threads.
The Git budget records CPU/GPU identity, driver, framebuffer extent, actual
present mode, route hash, baseline, and limits. The requested immediate mode
can fall back to the runtime preference (currently MAILBOX, then FIFO_RELAXED/
FIFO) when unsupported; the actual mode is part of the host
match. GPU timestamps arrive through frame-slot readback, so a sample can be
listed a few CPU frames later. Coverage below 95% invalidates the run.

The benchmark CLI defaults to `--resource-mode preloaded --present-mode mailbox`.
Preloaded mode pins the full sampled route corridor, waits for cell work, actor
assembly, collision broad-phase and GI preparation, and fences initial GPU uploads.
It rehearses the route once to exercise route-dependent resource initialization,
returns to the starting pose and waits again, then renders the configured warm-up
frames. Profiling starts at the runtime's explicit `benchmark measurement start`
frame, not at a fixed startup frame number. There is no frame-count fallback to
"ready"; the harness timeout fails incomplete preparation.

Raw CSV retains preparation for diagnosis. Timing and allocation summaries use
the same per-run measurement boundary and record preparation-frame counts.
Preloaded and streaming resource modes require separate calibration; reports
cannot be evaluated against a budget from the other mode. `--resource-mode streaming`
retains the fixed warm-up and unpinned route for streaming acceptance. All frames
and stalls after either mode's boundary remain in the measured window. MAILBOX is
the PERF-001 reference presentation mode; the strict gate rejects a different
selected mode in real reports. CPU loop intervals are not displayed cadence.

Timing CSV schema 3 attributes `interval_ms` to the frame on that row: it runs
from that frame's start to the next frame's start. The writer holds one sample
until that next start; the terminal row has a blank interval. The benchmark runs
four extra frames after the measured window to close its last interval and
collect delayed GPU results from the three frame slots before screenshot readback
and exit.

`frames.csv` retains raw GPU readback events with `gpu_submission_id` identifying
the original graphics submission. `submission_id` describes the current CPU
frame (zero means no submission). `attributed-frames.csv` contains the measured
window with GPU results joined to their originating frame and a
`gpu_readback_frame` column. GPU coverage is computed after this join, so warmup
results cannot substitute for missing measured samples. The reader rejects old
CSV schemas, duplicate/nonconsecutive frame IDs, invalid timings, inconsistent
submission outcomes, and ambiguous GPU events. Existing saved JSON reports can
still be checked with `--report`; rerun the runtime to obtain attribution data.

Timing rows also export the existing per-pass timestamp brackets (`gpu_main_ms`,
`gpu_shadow_ms`, `gpu_reflection_ms`, GI stages, AO, TAA, water and post-processing).
These are deferred GPU events with the same originating submission ID as
`gpu_ms`; the reporter joins all brackets together before selecting the measured
window. Missing or inactive conditional brackets stay blank. Reports retain
per-pass distributions and recorded-frame counts in each repetition. Brackets
may overlap (main contains its optional prewrite, and pipeline stages overlap);
do not add them to infer total GPU time. Older schema-3 captures without these
optional columns remain readable.

`gi_occupancy_publish_ms` measures frame-thread staging allocation and copying of
a completed occupancy result, not worker preparation. Initial occupancy can
prepare synchronously during loading. Opt-in presentation diagnostics separately
log each result's worker preparation duration; those logs are excluded from
normal timing runs.

Benchmark rows additionally expose `wait_frame_slot_ms`, `wait_acquire_ms`,
`wait_present_ms`, `wait_transfer_ms`, `queued_frames`, `render_attempted`, and
`present_accepted`. Acceptance means the presentation request was accepted by
Vulkan; it is not evidence that an image reached the display. `cpu_ms` and
`render_ms` remain elapsed durations including waits. `cpu_work_ms` and
`render_work_ms` subtract the four measured waits; other uninstrumented blocking
and OS preemption can still appear in these residual durations. Reports include
median/p95/p99/max/stddev for each phase and counts of skipped submissions and
unaccepted presents. The strict 90 Hz milestone gate rejects either outcome.

Bethesda timing rows further split the tick into session, actors, and streaming.
Streaming records the streamer's apply, renderer upload, resident callbacks,
eviction, renderer removal, and eviction callbacks. Eviction callbacks separate
collision, navigation, and door cleanup. Resident callbacks expose
runtime object registration, gameplay cell I/O, compilation, anchor publication,
living-world upsert, prepared physics insertion, lightweight collision, and
navigation. `resident_cells` counts cell arrivals on that frame. Nested values
are subsets: for example `gameplay_anchor_ms` is within `gameplay_publish_ms`,
which is within `gameplay_cell_ms`; do not sum them into `tick_ms`. The report
keeps distributions for each stage and the ten largest tick samples with their
stage values. These timers measure main-thread wall time, including blocking
inside a stage.

The initial budget was calibrated on Intel Core Ultra 7 258V / Intel LNL
graphics with FIFO presentation. It allows 25% above the measured p95 timing
and allocation baselines and 15% above peak RSS. A different host must run
`./iridius-bench balmora --calibrate` and review its resulting budget before
using the gate. Shared GitHub CI runs only the synthetic reporter and heap
counter tests and explicitly reports that the performance gate was not run.

## Verification

1. Synthetic reporter tests cover pass, budget fail, missing metric, and
   hardware mismatch.
2. `./iridius-bench balmora --calibrate` succeeds on local retail data with
   three optimized timing repetitions and three allocation repetitions.
3. `./iridius-bench balmora` produces a JSON report and passes its calibrated
   budgets on the same host.
4. A deliberately lowered budget fails with an actionable diagnostic.
5. Full CTest passes.

## Definition of Done

All required behavior and all five verification checks pass; only then mark
HARNESS-005 Implemented in `docs/PARITY.md`.

### Reflection control

`--reflection-material-culling automatic|enabled|disabled` compares the optimized
mirrored material-sidedness replay with the previous all-two-sided reflection.
The requested control is retained in run/report metadata. Keep resource mode,
route, extent, presentation and quality settings consistent in A/B runs; the
control does not change reflection resolution or update frequency. Saved endpoint
captures can be retained by diagnostic callers of `run_once(..., keep_endpoint=True)`.


Benchmark endpoint still capture is prepared only when its frame threshold is
reached; measured frames no longer record an unused screenshot copy. Benchmark
render/acquire waits explicitly retain the one-second bounded policy regardless
of endpoint capture, keeping image-acquisition stalls and rejected/skipped attempts
visible. Ordinary still warmup and video/frame-sequence capture behavior is retained.
MAILBOX requests five images for the three reference GPU slots, subject to surface
limits; reports continue to record the actual driver image count independently.

GPU quality comparisons can use `--render-scale` (0.3–1.0) and
`--reflection-divisor` (1–4). Output extent stays fixed; reports record quality
settings and actual render metadata. A quality change requires separate budget
calibration and cannot silently replace native-quality regression evidence.


### Foreground publication diagnostics (PERF-003)

The optional `publication_version=1` CSV extension records a shared foreground
allowance, slice target, consumed time, largest slice and stage, slice count,
deferrals and slice overruns. It preserves raw overshoot. Reports include
per-run distributions and frame-keyed outliers; old CSVs report unavailable
publication telemetry, while partial/invalid extension records are rejected.
Coverage currently includes cell apply, eviction and actor upload calls and is
explicitly marked incomplete. These fields do not establish the full PERF-003
byte, backlog, activation or latency gate. See
[PERF-003](../performance/PERF-003-budgeted-foreground-publication.md).


### Cell activation diagnostic extension

Schema 3 optionally appends `activation_version=1`: `schedule_gather_ms`,
`schedule_resolve_ms`, `gameplay_index_ms`, `gameplay_residency_ms`,
`cell_doors_ms`, `schedule_candidate_checks`, `schedule_reservation_checks`
and `activation_instances`. Timings accumulate per originating CPU frame;
multiple publications in a frame accumulate rather than overwrite. Schedule
gather/resolve/index timings nest inside `gameplay_upsert_ms`, residency refresh
can occur during activation or eviction, and doors nest inside callbacks.
Do not add these to their parent timings to reconstruct total tick time.
Schedule counts describe work performed, including recompilation of known cells.

Reports retain distributions and the callback outlier frames with existing
runtime-object, gameplay, physics, lightweight-collision and navigation timings.
Old CSVs explicitly have unavailable activation diagnostics. Partial versions,
missing/non-finite/negative values and fractional work counts are rejected.
Coverage is labeled incomplete: this is diagnostic attribution, not the full
PERF-003 activation/latency/byte/backlog gate. Engine CSV tests preserve originating
frame attribution and zero fresh-frame counters; reporter tests cover extension
validation and backward compatibility.


### Native-resolution quality presets

`odai --quality high|balanced|low` (or `ODAI_QUALITY`) selects startup defaults.
All three retain native scene scale, TAA and single-sample geometry. Individual
`ODAI_*` overrides win; existing launches without a preset retain their defaults.

| Setting | High | Balanced | Low |
| --- | --- | --- | --- |
| Scene scale / TAA | 1 / on | 1 / on | 1 / on |
| Volume GI / exterior screen GI | on / on | off / off | off / off |
| AO | XeGTAO | XeGTAO | off |
| Near / far shadow resolution | 2048 / 2048 | 2048 / 1024 | 2048 / 512 |
| Shadow distance (world units) | 50000 | 50000 | 12000 |
| Reflection extent divisor | 2 | 4 | 4 |

Balanced loses indirect illumination and distant shadow/reflection detail. Low
also loses contact darkening and distant cast shadows. AA can be overridden
with `ODAI_TAA` and `ODAI_MSAA`; retaining TAA is recommended for texture and
foliage shimmer. These are quality trades, not equivalent-quality optimization.

Example benchmark: `./iridius-bench balmora --resource-mode streaming
--extent 1920x1080 --quality balanced --render-scale 1 --present-mode mailbox`.
The reporter stores the runtime's effective preset settings under
`render_quality.preset_settings`; preset or individual lighting changes require
recalibration even when scene/reflection extents match. Preset requests fail if
the runtime does not emit their identity. Explicit `--reflection-divisor` overrides
the preset; its default is 2 for high/legacy and 4 for balanced/low.


### PERF-001 90 Hz milestone

Use `--target-90hz` with `balmora --resource-mode streaming --extent 1920x1080
--quality balanced --render-scale 1 --present-mode mailbox
--present-completion disabled` and a separate native/balanced calibration.
Median/p95 must be <=1000/90 ms, p99 <=13 ms, maximum <=16.67 ms and
p99-minus-median <=3 ms. No routine long frames or skipped/rejected submissions
are permitted. Exactly three timing repetitions must pass. Real milestone reports reject
another route, preloaded mode, a reduced scene scale, another output extent, another preset,
disabled TAA or a selected presentation mode other than MAILBOX. Calibrated
hardware/power/effective-quality identity checks still apply.

`--target-120hz` remains the historical stretch gate (8.33 ms median/p95,
10 ms p99); it is mutually exclusive with `--target-90hz`. PERF-001 closure
uses the uncapped MAILBOX rendering-capacity gate and reference-host regression
enforcement. Uniform physical 90 Hz displayed cadence remains an optional
separate diagnostic, not a PERF-001 completion requirement.

### Deadline FPS limiter

`ODAI_MAX_FPS=90` enables the application's Godot-style deadline accumulator.
Zero (the default) disables it; valid positive settings are 1 through 1000 FPS.
The benchmark's `--max-fps` argument sets this explicitly, clearing inherited
runtime settings. Early frames sleep until an accumulated monotonic deadline;
late frames proceed without waiting, and schedule debt is bounded to one period.
The integer-microsecond period follows Godot's limiter convention.

CSV schema 3 adds `pacing_version=1`, `max_fps`, `pacing_wait_ms` and
`pacing_late_ms`. Waits are included in wall intervals and excluded from active
CPU work and heap measurement. Lateness includes sleep overshoot. Reports record
per-run distributions and fingerprint the limiter configuration; a paced run
requires separate calibration. `--target-90hz` still requires uncapped capacity
evidence. Paced intervals and physical display cadence are separate measurements.

### Presentation controls and native feedback

`--wsi automatic|wayland|x11`, `--swapchain-images 0..16` and `--fullscreen`
control the window/presentation configuration explicitly. Zero images preserves
the renderer policy; explicit image counts do not increase GPU frame slots.
Reports fingerprint actual WSI, image count and window output. The optional
`gdctl show` snapshot records compositor mode and VRR policy before and after
runs; a transition invalidates a run. This policy does not prove a window uses VRR.

`--present-feedback` captures X11 X Present CompleteNotify UST/MSC, serial and
mode in a separate CSV. Unsupported platforms fail the requested capture.
Only the observer's own special event queue is consumed. Serial numbers map to
accepted-present ordinals including warmup; CPU poll attribution and GPU IDs
are not server presentation timestamps. Reports preserve skips and duplicate
completion timestamps, full measured coverage and distinct completion intervals.
`--target-display-90hz` requires three complete captures, no skips/duplicates,
and the unchanged cadence limits. It is separate from uncapped capacity.

The strict capacity gate defaults to `benchmarks/balmora-90hz.json`. Real reference
runs enforce optimized CMake cache configuration, Intel 258V/LNL identity,
AC power and settled performance governor/EPP policies. Failed strict target
calibration leaves an existing budget untouched and saves diagnostic evidence.

X Present reports also label `clock_scope=x_server_completion`, report MSC step
counts, MSC regressions, observed MSC rate and the rate of distinct completion
timestamps. MSC rate is computed from the captured server clock, not the GLFW
monitor mode; it does not establish physical refresh rate under XWayland.
Native cadence diagnostics reject MSC regressions. The historical
`distinct_presentation_interval_ms` field retains its name for compatibility,
but represents distinct server completion timestamps. See
[display pacing controls](../../architecture/display-pacing.md).

`--present-timing --wsi wayland` opts into passive `VK_EXT_present_timing` and
writes per-run `vulkan-presentation.csv` stage feedback. Unsupported requested
captures are invalid benchmark runs; the runtime itself falls back normally.
Reports and budgets fingerprint `present_timing_capture` separately from X
Present instrumentation. This does not enable presentation scheduling or change
the existing display gate. Details and CSV clock semantics are documented in
[optional Wayland capture](../../architecture/display-pacing.md#optional-wayland-timing-capture).


`--present-pacing --max-fps N --wsi wayland` enables calibrated present-feedback
frame-start pacing and implies `--present-timing`. A positive FPS ceiling is
required. Fixed refresh chooses an integral refresh cadence (90 ceiling on
120 Hz selects 60 FPS); verified variable refresh permits non-integral periods.
CSV `present_pacing_version=1` records requested/locked state, effective period,
start wait, lateness, signed phase error and feedback age. The reporter records
lock/fallback coverage and fingerprints the strategy. Unsupported or stale
feedback falls back at runtime; an explicitly requested run that never locks
is invalid. See [feedback pacing](../../architecture/display-pacing.md#optional-feedback-pacing)
for calibration and scheduling policy.
