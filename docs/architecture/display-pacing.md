# Display pacing follow-up

PERF-001 is complete against its accepted native-resolution 90 Hz MAILBOX
rendering-capacity gate. This follow-up investigates visible smoothness and
latency independently; it does not change that gate or the committed budget.

## Measured controls (2026-10-06)

Twelve optimized captures use the Balmora streaming route with actors enabled,
native 1920x1080 balanced/TAA, X11/XWayland fullscreen, three GPU frame slots,
240 warmup frames and 1200 measured frames per capture. The output is reported
as 120 Hz, with VRR disabled. AC/performance policy is settled before each
series and restored afterward. Each configuration has two repetitions.

| Presentation / cap | Images | CPU interval p95 ms | Distinct completion p95 ms | Duplicate timestamps per run | Skips per run |
| --- | ---: | ---: | ---: | ---: | ---: |
| MAILBOX / 90 | 7 | 11.155–11.157 | 25.115–25.169 | 494–501 | 0–2 |
| MAILBOX / 60 | 7 | 16.716–16.718 | 33.520–33.739 | 151–407 | 1–2 |
| MAILBOX / uncapped | 7 | 10.446–10.488 | 41.793–41.822 | 881–887 | 1–2 |
| FIFO / 60 | 7 | 16.719–16.720 | 17.675–20.244 | 0 | 0 |
| FIFO / uncapped | 7 | 10.527–10.555 | 16.300–16.393 | 0 | 0 |
| FIFO / 60 | 3 | 16.715–16.716 | 17.665–19.562 | 0 | 0 |

FIFO at 60 gives the most promising controlled delivery here. However, its
completion maxima still reach 44–62 ms across these four captures. Reducing
the swapchain image count does not reliably remove the tails. Uncapped FIFO
has a completion median near 8.334 ms but p95 near 16.3 ms and maxima near
55–60 ms; it does not sustain uniform 120 Hz delivery.

These are **X server completion timestamps**, not measured panel scanout.
GLFW's advertised output refresh is not enough to interpret XWayland MSC as
a hardware vblank counter. The reporter now labels this clock scope and reports
MSC step counts, regressions and observed completion rates separately. The
existing 16.67 ms long-frame counter belongs to the historical 90 Hz diagnostic;
small sleep overshoot at a 60 FPS cap must not be called a missed refresh merely
because it crosses that number.

Local evidence: `/tmp/display-pacing-controls/`,
`/tmp/display-pacing-fifo-images3/`, `/tmp/display-pacing-summary.json` and
`/tmp/display-pacing-vulkaninfo.txt`. No retail assets or capture files are
committed. All 45 reporter tests pass, including duplicate timestamp and MSC
regression cases. These controls are diagnostics, not new calibrations.

## Opportunities

1. **Measure and schedule delivery on native Wayland.** The Intel LNL driver
   exposes `VK_EXT_present_timing` revision 3. Its Wayland surface advertises
   queue-operations-end and first-pixel-out timing plus absolute-time scheduling;
   its X11 surface advertises queue-end/dequeue timing and relative scheduling.
   The renderer now has an opt-in passive capture path for this extension. Its older
   `VK_GOOGLE_display_timing` path is unavailable on this driver. Implement an
   optional, feature- and surface-gated timing path, preserving unavailable
   feedback explicitly. Measure actual frame delivery before treating a
   completion timestamp as proof of uniform scanout.
2. **Align the pacing period with the output.** With fixed 120 Hz, target 60 or
   120 displayed updates per second. A 90 FPS cap cannot give uniformly spaced
   updates on that fixed refresh lattice. Verified VRR could support a 90 FPS
   target, but compositor policy alone does not prove the application uses it.
   Current native balanced GPU p95 is about 10.110 ms in the accepted reference,
   so sustained 120 Hz requires roughly 1.78 ms of GPU savings just to reach its
   8.333 ms budget, plus margin for streaming tails.
3. **Bound queue latency and sample input after pacing waits.** Separate reusable
   GPU slots from outstanding presentation depth. Test one or two outstanding
   presents while preserving useful CPU/GPU overlap. A long GPU wait currently
   occurs in rendering after input and simulation; a frame-start admission wait
   could reduce input age. Measure input-to-submit and delivery latency before
   adopting a smaller queue, rather than assuming fewer images is faster.
4. **Remove remaining compositor/acquire and publication tails.** A smooth CPU
   cap is insufficient when delivery has gaps. Keep wall, active CPU, GPU,
   acquire, queue and delivery distributions separate. Investigate native
   Wayland's periodic acquire stalls with display feedback, and continue bounded
   publication work under PERF-003. Preserve full resolution and TAA.

The immediate comparison setting is `ODAI_WSI=x11 ODAI_PRESENT_MODE=fifo
ODAI_MAX_FPS=60`; fullscreen and image-count controls remain optional. This is a
candidate for subjective comparison, not a new runtime default or a claim of
perfect pacing. Optional Wayland timing capture and frame-start feedback pacing
are now implemented; their measured controls are described below.

[Vulkan presentation modes](https://docs.vulkan.org/refpages/latest/refpages/source/VkPresentModeKHR.html)
define MAILBOX replacement and FIFO ordering. The
[present timing specification](https://docs.vulkan.org/features/latest/features/proposals/VK_EXT_present_timing.html)
defines stage-specific feedback and scheduling facilities; advertised support
must be checked per device and surface.

## Optional Wayland timing capture

`ODAI_PRESENT_TIMING=1` enables passive `VK_EXT_present_timing` feedback on
Wayland. It is off by default. `ODAI_PRESENT_TIMING_CSV=/tmp/present-timing.csv`
writes a separate CSV; use `--present-timing --wsi wayland` in the benchmark
for per-run `vulkan-presentation.csv` files. The benchmark fingerprints this
instrumentation separately, requires an available capture when explicitly
requested, and prevents comparison with a non-instrumented calibration.

The renderer probes the extension dependencies, `presentTiming`/`presentId2`
features, surface present-ID support and the first-pixel-out stage. Unsupported
platforms/devices/surfaces continue normal rendering with timing disabled.
Older headers compile an unavailable stub. Missing entry points, queue allocation
failure or capture-file failure also leave normal presentation available.

Swapchains use the timing and present-ID flags only when supported. Timing
requests share the existing present-ID sequence, and work with present-completion
tracking enabled or disabled. The driver results queue holds at most 64 requests;
complete reports free slots. Delayed feedback skips new timing requests when
full, without blocking or retrying a present with consumed semaphores. Polling
is asynchronous and uses fixed result storage. Errors or clock-domain changes
disable capture until swapchain recreation. Retirement logs unavailable reports.

CSV version 1 records swapchain generation, present ID, report completion, stage,
stage time in nanoseconds, returned time-domain type/ID, refresh properties and
timing/domain counters. First-pixel-out is stage 4. Complete reports with no
stage timestamp are explicitly recorded as unavailable (stage/time zero).
Stage clocks are not silently treated as CPU steady-clock timestamps. Requests
use targetTime zero: absolute/relative scheduling features are not enabled, and
passive capture alone does not change frame pacing.

`--target-display-90hz` remains the separate X Present diagnostic; it does not
consume this new CSV or certify these captures. Do not infer latency or physical
90 Hz acceptance from the existence of a timing file alone.

Verification for the optional capture: optimized build, all 66 CTest targets,
bounded-request policy tests and 47 reporter tests pass. Native 1920x1080
MAILBOX and FIFO runs with present completion enabled each match all 1200
measured present IDs to first-pixel-out records without reported Khronos
validation errors. A separate completion-disabled Wayland capture also passes
API validation (fullscreen 1440x900; not native-1080p acceptance). An X11 smoke
with the option requested and completion disabled passes validation, logs timing
unavailable, and creates no timing CSV. Diagnostic evidence remains local in
`/tmp/ext-present-timing-final-validation/` and
`/tmp/ext-present-timing-fallback-validation.log`; power policy is restored.

The two native validation captures at a 60 FPS cap report first-pixel interval
p95 16.671 ms for FIFO and 24.998 ms for MAILBOX, with maxima 66.667 and
41.667 ms respectively. These single instrumented runs verify usable feedback;
they are not performance acceptance or proof that scheduling has been fixed.

## MAILBOX + Wayland jitter benchmark (2026-10-06)

Three interleaved pairs compare a 90 FPS cap with uncapped rendering. Each uses
native 1920x1080 windowed balanced/TAA, actors-enabled Balmora streaming, seven
MAILBOX images, three GPU slots, 240 warmup and 1200 measured frames. Passive
EXT timing is enabled, Vulkan validation and present-completion waits are off,
and the fixed 120 Hz display/VRR-off configuration is retained. Settled
AC/performance policy is restored afterward. These are timing diagnostics,
not allocation runs or replacement PERF-001 calibration.

Jitter below means p99 minus median. First-pixel intervals use distinct positive
stage-4 timestamps within one swapchain/time-domain epoch, matched to measured
presents by generation and present ID. Zero timestamps are counted explicitly;
CPU poll time and GPU submission IDs are not substituted.

| 90 FPS repetition | CPU jitter ms | First-pixel median ms | First-pixel p99 ms | First-pixel jitter ms | Maximum first-pixel gap ms | Unavailable first-pixel timestamps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0893 | 8.335 | 16.670 | 8.335 | 58.332 | 8 |
| 1 | 0.0480 | 8.335 | 16.670 | 8.335 | 66.668 | 8 |
| 2 | 0.0531 | 8.335 | 16.670 | 8.335 | 58.334 | 5 |

All six runs have 1200 complete reports and zero missing reports; a complete
report need not contain a nonzero first-pixel timestamp. Capped CPU maxima are
11.242–11.502 ms. First-pixel intervals alternate predominantly between one and
two 8.333 ms refresh periods, as expected for 90 FPS on fixed 120 Hz. Larger
seven/eight-period delivery gaps remain despite steady CPU frame starts.

Uncapped CPU jitter is 2.657–2.830 ms, with maxima 15.007–40.569 ms. Two of
three uncapped runs have routine-long-frame outliers (34.870 and 40.569 ms);
the largest is dominated by a 31.873 ms acquire wait. Uncapped first-pixel
median is 8.334 ms, p99 16.669 ms, jitter 8.335 ms and maximum gap
33.335–58.336 ms. There are 57–62 unavailable first-pixel timestamps per run.

Passive timing exposes the delivery problem; it does not fix it. Uniform
90 Hz delivery on fixed 120 Hz remains impossible, and the rarer delivery gaps
are a separate issue requiring investigation. These measurements do not alter
PERF-001's accepted X11 MAILBOX capacity reference or runtime defaults.

Local raw CSVs, logs, fingerprints and power snapshots are in
`/tmp/ext-present-timing-mailbox-jitter/`; `jitter-summary.json` contains per-run
coverage, clock/refresh data, distributions, refresh-tick histograms and slow
CPU-frame attribution. All timed runs explicitly log validation off.

## Optional feedback pacing

`ODAI_WSI=wayland ODAI_PRESENT_MODE=mailbox ODAI_MAX_FPS=90
ODAI_PRESENT_PACING=1` enables calibrated frame-start pacing. It implies present
timing capture support, but does not require writing a timing CSV. In the harness,
use `--wsi wayland --present-mode mailbox --max-fps 90 --present-pacing`.
The option is off by default. Unsupported surfaces or unavailable/stale feedback
fall back to the existing deadline limiter. An explicitly requested benchmark
with no locked frames is invalid, and partial fallback coverage is reported.

On fixed or unknown refresh, the ceiling selects an integral number of refresh
periods: this fixed 120 Hz display with a 90 FPS ceiling uses approximately
16.667 ms (60 FPS). Only a driver-reported variable refresh interval permits a
non-integral period. This is a display smoothness option, not a 90 Hz capacity
measurement or a change to PERF-001.

The controller requests first-pixel-out and queue-operations-end timestamps.
Present-stage-local clocks can have unrelated origins; each stage is calibrated
independently into the host steady-clock timeline. Calibration is refreshed each
second and rejected if its reported deviation plus half the host call span
exceeds 0.5 ms. An uncertain recalibration is retried next frame while the
previous accepted mapping remains usable for at most two seconds; it does not
replace that mapping or immediately break cadence. Feedback older than 250 ms
is unusable. Clock-domain changes
disable timing until swapchain recreation. Missing/zero timestamps remain
unavailable rather than becoming synthetic delivery samples.

First-pixel feedback estimates refresh phase with bounded corrections. Calibrated
queue-end minus frame start estimates the render work budget, increasing quickly
and decreasing slowly, with 1.5 ms readiness margin. Late deadlines advance to
the next cadence slot without catch-up bursts. The wait occurs before event
polling, input and simulation, so it does not age an already sampled input.
MAILBOX continues to use Vulkan targetTime zero; it cannot legally accept a
nonzero EXT target time.

Frame CSV schema 3 adds `present_pacing_version=1`, requested/locked flags,
effective period, frame-start wait, deadline lateness, signed phase error and
feedback age. These waits precede the corresponding frame; the existing end-of-
frame limiter wait columns retain their original meaning. Benchmark reports
record lock coverage and effective cadence, and fingerprint the pacing strategy
separately from passive instrumentation.

[Calibrated timestamps](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetCalibratedTimestampsKHR.html),
[stage-local clock scope](https://docs.vulkan.org/refpages/latest/refpages/source/VkTimeDomainKHR.html),
and [present target restrictions](https://docs.vulkan.org/refpages/latest/refpages/source/VkPresentTimingsInfoEXT.html)
define these clock and MAILBOX constraints.

### Feedback comparison (2026-10-06)

Three interleaved pairs compare fixed 60 FPS/passive capture against a 90 FPS
ceiling with feedback pacing (effective 60 FPS). All six optimized runs use the
same native 1920x1080 windowed balanced/TAA Balmora streaming route, actors,
MAILBOX, seven images, three GPU slots, 240 warmup and 1200 measured frames.
Validation and present-completion waits are off; the fixed 120 Hz output has VRR
disabled. AC/performance policy is settled before the series and restored to
balanced afterward.

| Strategy / repetition | CPU jitter ms | First-pixel p95 ms | First-pixel p99 ms | Maximum first-pixel gap ms | Unavailable pixel timestamps | Feedback lock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 60 / 0 | 0.0586 | 16.670 | 16.671 | 58.333 | 3 | — |
| Feedback / 0 | 0.0876 | 16.670 | 24.997 | 66.666 | 4 | 100% |
| Fixed 60 / 1 | 0.0921 | 24.998 | 25.002 | 58.334 | 3 | — |
| Feedback / 1 | 0.0831 | 16.670 | 25.000 | 41.667 | 2 | 100% |
| Fixed 60 / 2 | 0.0900 | 16.671 | 25.001 | 66.669 | 4 | — |
| Feedback / 2 | 0.0892 | 16.670 | 25.000 | 74.998 | 5 | 100% |

Jitter is p99 minus median. Each run has all 1200 complete measured timing
reports; unavailable timestamps are not replaced with CPU times. Distinct
positive first-pixel timestamps are compared within a single clock epoch. The
two-refresh share rises from 3328/3587 (92.8%) for the fixed cap to 3445/3586
(96.1%) with feedback. Feedback CPU maxima are 16.834–16.992 ms; phase-error
p99 is 0.036–0.069 ms and deadline-lateness p99 is 0.122–0.125 ms.

This improves typical cadence consistency, but does **not** establish a physical
p99 jitter pass. Long gaps between usable timestamps require checking intervening
unavailable reports before treating them as actual display stalls. The best fixed-cap repetition
has a better p99 than any feedback repetition, and the worst feedback gap is
larger than the controls. Uniform physical delivery is therefore still an open
follow-up; keep feedback opt-in rather than replacing the runtime default. The
CPU starts remain steady during these delivery outliers. Investigate compositor,
WSI and driver behavior before assigning their cause or adding queue waits.

Final verification: optimized build, 66 CTest targets and 48 reporter tests pass.
A separate native MAILBOX run with present completion and Khronos validation
enabled has 1200/1200 timing reports, 100% measured feedback lock and no reported
Vulkan validation errors. An X11 smoke with feedback requested, completion waits
disabled and validation enabled renders normally with zero feedback locks and no
EXT timing file or reported validation errors; evidence is in
`/tmp/present-feedback-fallback-smoke/`. Local evidence: `/tmp/present-feedback-stable-controls/`
(raw files, binary fingerprints, power snapshots and `jitter-summary.json`) and
`/tmp/present-feedback-stable-validation/`. Earlier provisional series in
`/tmp/present-feedback-controls/` and `/tmp/present-feedback-calibrated-controls/`
are diagnostic iterations, not the final comparison. No game assets or capture
files are committed.

### CPU attribution of 25 ms and 75 ms gaps

Present-ID correlation separates consecutive-frame delays from gaps spanning
unavailable first-pixel results. The final feedback captures contain 66 roughly
25 ms gaps between consecutive measured presents. Their CPU start spacing has
median 16.706 ms and maximum 16.810 ms; these are not 25 ms CPU loop stalls.
Queue-operations-end spacing has median 18.437 ms, however, corresponding to
a median 1.815 ms increase in readiness delay relative to CPU starts. Forty of
the 66 gaps are followed immediately by an approximately 8.333 ms interval,
consistent with a missed 120 Hz refresh followed by recovery. This is evidence
of readiness/refresh phase sensitivity, not proof of compositor-only stalls.

Some readiness delays coincide with CPU streaming/publication spikes. In
feedback repetition 0, presents 572→573 have a 24.998 ms first-pixel interval.
CPU work rises from 3.731 to 9.956 ms, including a 7.054 ms tick and 3.914 ms
publication dominated by cell activation. The matching GPU submissions rise
from 8.365 to 9.535 ms. CPU starts are only 16.678 ms apart, but queue-end
spacing is 24.572 ms. The pacing loop absorbs the extra work by sleeping less
afterward, which hides the late readiness if only CPU start intervals are read.
CPU publication is therefore a plausible contributor to missed refreshes.

Other cases primarily coincide with GPU variation: repetition 1, presents
936→937, has CPU work 1.572→1.786 ms and GPU work 7.571→11.044 ms, followed
by a 25.000 ms first-pixel interval. CPU-side and GPU-side contributors must
remain separate. Existing captures lack the intended delivery deadline and
calibrated absolute readiness in the CSV, so they cannot establish the exact
readiness margin at the compositor latch for every event.

The 74.998 ms maximum in repetition 2 spans presents 262→266. Presents 263,
264 and 265 all have complete timing reports but zero first-pixel timestamps.
CPU start span is 66.814 ms across four ordinary frames; queue-end span is
67.045 ms. In the surrounding window, CPU work is at most 3.472 ms, GPU work
at most 8.201 ms, acquire wait at most 0.091 ms and pacing lateness at most
0.087 ms. There is no corresponding 75 ms CPU or GPU stall. The extension
reports zero when stage timing is unavailable; it does not establish whether
these intermediate images were displayed, replaced, or simply unmeasured.
The earlier maximum must therefore be called a **gap between usable timing
samples**, not a demonstrated 75 ms panel freeze.

Queue-end and first-pixel spacing are computed within their own stage clocks;
raw timestamps from different stage-local origins are never directly subtracted.
GPU timings are matched by GPU submission ID rather than assigned to the CPU
frame that happened to receive their asynchronous query result. Local detailed
evidence is `/tmp/present-feedback-stable-controls/gap-attribution.json`.

Next fixes to investigate are bounding cell-activation/publication work and
recording intended delivery, calibrated readiness and readiness margin per
present. A larger readiness reserve may help variable work, but it requires a
matched latency/cadence comparison before adoption. Zero-timestamp spans need
independent compositor/presentation evidence before assigning a stall cause.

[Vulkan past presentation timing](https://docs.vulkan.org/refpages/latest/refpages/source/VkPastPresentationTimingEXT.html)
defines zero stage timestamps as unavailable results.


### Activation follow-up

Worker-prepared CollisionWorld buckets and borrowing immutable schedule inputs
reduce peak activation callbacks from 2.94–3.83 ms to 1.19–1.35 ms in three
matched native-resolution pairs. Collision installation is 0.005–0.007 ms and
schedule gather maxima are 0.120–0.146 ms. All runs activate the same 15 cells
and 1769 instances. Three-refresh sample gaps decline from 79 to 49, but p99
delivery remains about 25 ms. Whole callbacks and cumulative publication can
still exceed their budgets, so this is an improvement rather than a hard bound.
See [PERF-003 activation evidence](../capabilities/performance/PERF-003-budgeted-foreground-publication.md#activation-cost-reduction--2026-10-06)
for controls, verification and remaining work.


The subsequent activation callback increment moves gameplay catalog copying,
schedule compilation and index rebuilding to workers behind a nonblocking
activation prerequisite. Three new matched native streaming pairs reduce callback
maxima from 1.08–1.30 ms to 0.54–0.91 ms and publication frames over 1.25 ms from
46 to 10, while native first-pixel p99 stays near 25 ms. A pair still contains
54–57 ms `cell_geometry` spikes without activation callbacks. Peak RSS rises
about 20–36 MiB. This is a CPU publication improvement, with remaining object
registration, geometry and memory gates; it does not establish improved physical
cadence. Details and raw evidence are in the deferred gameplay activation section
of [PERF-003](../capabilities/performance/PERF-003-budgeted-foreground-publication.md).
