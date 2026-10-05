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
repetition and the strict 120 Hz gate requires every repetition to pass.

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
unaccepted presents. The strict 120 Hz gate rejects either outcome.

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
