# Legacy Anvil 60 FPS playtest profile

Local measurement: 2026-11-28. This tunes the existing optimized legacy ODAI
executable, not the headless Aether implementation. No renderer code or global
quality defaults were changed and no compatibility claim is added.

## Launch

```sh
scripts/play-anvil-60.sh
```

The script selects the Anvil harbor showcase, balanced quality, a 60 FPS deadline
cap and 0.75 internal render scale. The performance overlay is enabled. It uses
the existing local repair overlay when available; game content is not committed.
It starts a fresh showcase view (`--no-resume`), not a saved player location.
Environment overrides remain available, including `ODAI_RENDER_SCALE=1` to
restore native resolution and `ODAI_ANVIL_BINARY` to select another build.
Additional CLI arguments are forwarded. Default game installation discovery is
unchanged; use `--oblivion-data /path/to/Data` for another installation.

## Measurement

Intel Graphics (LNL), Wayland/GNOME, 3840x2160 120 Hz display. The 1280x720 logical
window has a 2133x1200 framebuffer at desktop scale 1.6667. The tuned scene renders
at 1600x900 with temporal upscaling; UI/presentation remains 2133x1200. Balanced
reduces reflection resolution and lighting/shadow costs. Reduced internal
resolution can soften fine detail; the choice is confined to this launch profile.

Captured `ODAI_FRAME_STATS_CSV` with `ODAI_BENCHMARK_CSV=1`, excluding the first
120 rows from each summary. Runs used the same showcase startup, repair overlay,
hour 14 and Clear weather, without an automated camera route. These interactive
measurements can be affected by input, streaming, thermal state and desktop load;
they are not a controlled renderer-code A/B experiment. GPU values are deferred
timestamp samples; their distributions are summarized independently, not paired
with the current CPU row.

| Configuration | Frames after warmup | Interval p50/p95/p99 (ms) | GPU p50/p95/p99 (ms) |
| --- | ---: | --- | --- |
| Original, native, uncapped; 25 s | 1435 | 16.219 / 22.653 / 25.608 | 15.866 / 21.297 / 23.605 |
| Balanced, native, uncapped; 25 s | 1284 | 16.946 / 29.370 / 40.614 | 16.577 / 28.368 / 38.183 |
| Balanced, 75%, cap 60; 30 s | 1677 | 16.666 / 16.700 / 16.754 | 11.086 / 14.447 / 15.806 |
| Saved script with overlay, repeat 30 s | 1680 | 16.666 / 16.703 / 16.761 | 11.599 / 15.086 / 16.444 |

The initial tuned run had three measured intervals above 17 ms, maximum 18.048 ms.
The repeat run had a maximum interval of 19.051 ms.
The last CSV row has no interval because no subsequent frame starts. Native
balanced alone did not establish stable 60 FPS. The tuned run achieved near-60
pacing with GPU headroom at this scene; traversal and other viewpoints can still
cause spikes. This is not a guarantee of 60 FPS throughout the world.

Raw local CSVs are retained under `captures/anvil-60fps/` (ignored captures).
The existing runtime reports a presentation-completion timeout and disables that
feedback path; these are application frame intervals, not compositor-confirmed
display times. The existing deadline limiter remains in use.

## Validation

`bash -n scripts/play-anvil-60.sh` and `git diff --check` passed. The launch script
was also executed for a repeat measurement. No C++ or shader implementation
changed, so no new compilation or sanitizer run was performed for this tuning.

## Camera-motion ghosting comparison

The user reported trails behind buildings/characters while moving the camera.
Scene temporal reconstruction is a candidate, not a confirmed shader defect.
`scripts/play-anvil-no-temporal.sh` disables `ODAI_UPSCALER` and `ODAI_TAA`,
retaining the 75% render scale, balanced settings and 60 FPS deadline cap. Water
reflection history is intentionally unchanged to isolate scene reconstruction.
This alternative can increase edge shimmer/aliasing and does not repair temporal
reprojection. The original launch profile remains unchanged.

The comparison requested a 20-second capture but ended after approximately
12 seconds (728 CSV rows); no full 20-second completion is claimed. After the
first 120 rows, interval p50/p95/p99 was 16.666/16.706/16.734 ms, maximum 18.622 ms.
GPU p50/p95/p99 was 10.456/14.423/16.288 ms. Logs report `upscaler: off` and the
same 1600x900 scene / 2133x1200 presentation extents; TAA GPU timings are absent.
The CSV is retained alongside the prior captures. The wrapper passed `bash -n`.
Visual confirmation that this removes the reported trails remains pending.

The user subsequently localized the artifact to pylon reflections on the water.
It persisted with both scene history and `ODAI_WATER_REFLECTION_TAA=0` disabled,
so disabling temporal history is not a confirmed fix. Source inspection found
three offset planar-reflection taps and a blend with screen-space reflection,
which could produce spatially doubled silhouettes. A further diagnostic launch
sets `ODAI_WATER_PLANAR_REFLECTIONS=0` with both temporal paths still disabled.
This removes a reflection source and is not a production fix. Visual confirmation
of that isolation test remains pending; no shader implementation was changed.

The artifact also persisted with planar reflections disabled. Thus the offset
planar taps are not established as its source. The next comparison uses existing
`ODAI_WATER_DEBUG=5` with planar and temporal paths disabled: the water shader
returns reflectionColor before refraction and final water composition. This
isolates the remaining screen-space reflection/sky path. User visual evidence
is still required; no source-level fix has been justified or applied.

## Refraction edge fix (2026-11-28)

The user reported the original ghosting disappeared in reflection-only mode,
while different reflection artifacts became visible. This implicates refraction
or final composition, but does not identify a unique root cause.

The focused shader change removes the undistorted opaque-scene fallback on a
missed refraction ray. That fallback could alternate an undisplaced pylon image
with displaced hits. Misses now retain the existing water-body color. Valid hits
use four bilinear-footprint color taps, rejecting taps above water or on another
depth surface, then renormalizing surviving weights. This prevents a foreground
pylon's RGB from entering a hit validated against submerged depth. Normal water
composition, planar reflection and both temporal paths are restored for testing.
No game-data interpretation or renderer-wide quality default changed. Existing
uncommitted shader and test changes were preserved.

Validation executed:

- Focused imported render policy suite compiled directly with GCC C++23, O2,
  assertions enabled; passed. Synthetic fixtures cover bright dry-pylon bleed,
  submerged depth discontinuities, missing depth, surface-height rejection and
  near/distant depth precision tolerance. The shared tap-weight helper is used
  by the shader and CPU tests; these tests do not prove visual correctness.
- The same suite compiled with ASan/UBSan and executed outside tracing with leak
  detection and halt-on-error enabled; passed.
- Raster and ray-query water variants compiled with the installed Slang compiler
  using the existing build's flags; both passed `spirv-val`. Compiled outputs
  were installed into the existing optimized runtime's shader resource directory.
- `git diff --check` passed. The full legacy CMake build was not completed:
  its old cache attempted the new default Aether configure, and was interrupted.
  Navigation reported a stale map. Direct focused compilation avoided changing
  unrelated legacy build configuration or regenerating navigation maps.

Normal-water runtime measurement produced 1053 CSV rows over 17.55 seconds
(the requested 30-second run ended early). After 120 warmup rows, frame interval
p50/p95/p99 was 16.665/16.706/16.769 ms, maximum 18.626 ms. GPU p50/p95/p99 was
11.684/15.184/17.179 ms; water GPU median/p95 was 0.332/0.614 ms. This retains
near-60 pacing in the observed harbor sample, not a guarantee across traversal.
No renderer-owned live-image leaks were reported at shutdown.

Visual confirmation at the user's affected pylon remains pending. Ray misses
can produce flatter water and screen-space occlusion/disocclusion limitations
remain. This change must not be described as a confirmed elimination of every
water artifact. Raw timings: `captures/anvil-60fps/anvil-refraction-fixed.csv`.

## Screenshot follow-up: overlapping reflection images

The user supplied a screenshot showing broad faint boat/dock imagery on the water
and reported that the refraction edge fix was insufficient. Local refraction-only
captures at the startup view and yaw 95/pitch -20 did not reproduce that exact
view; neither capture establishes that refraction is correct everywhere.

Normal rendering also combined three displaced planar taps and retained a fixed
18% contribution from another reflection projection. The follow-up removes the
offset copies, uses one wave-distorted planar lookup, and gives matching planar
coverage full ownership of reflected color. Local screen-space reflection is
retained for uncovered water. This is a concrete double-image prevention change,
not yet proof that the supplied screenshot's artifact is completely resolved.

The focused render policy suite passed optimized and ASan/UBSan builds (leak
detection enabled), including a bright local-pylon fixture that must contribute
zero under full planar coverage and uncovered/boundary cases. Both Slang variants
compiled and passed SPIR-V validation. Normal water and the 60 FPS profile were
relaunched with timings at `/tmp/anvil-single-reflection.csv`. Existing limitations
of direct focused builds, screen-space misses and user visual confirmation still
apply. No temporal or planar effect is disabled in this normal rendering run.

## Reproduced pylon refraction and subsequent visual-profile work

Saved the user's camera at (-192846.328125, 420, 33456.1953125), yaw
47.37328, pitch -23.20797. Normal/refraction-only/reflection-only captures from
that position reproduced the broad boat/pylon copy in refraction. Tightened
refraction acceptance to depth precision (instead of half a coarse ray step),
enforced the previously unused displacement limit, and smoothly faded excessive
displacement to body color. The rejected-hit fallback now excludes procedural
bottom tint derived from unrefracted scene geometry. The displaced boat texture
was reduced in the captures; pylon-shaped bands remained, so complete resolution
is not claimed. Captures and view state are local under `captures/anvil-60fps/pylons/`.

New confidence fixtures passed the focused optimized rendering policy suite and
ASan/UBSan with leak detection. Raster and ray-query Slang variants compiled and
passed SPIR-V validation. The user then requested cinematic lighting, TAA and
4x MSAA. Water debugging remains unresolved while that requested profile is
implemented separately; do not treat its changed water appearance as proof of a fix.


## Cinematic 4x MSAA follow-up (2026-11-28)

Dedicated single-sample planar pipelines now coexist with the multisampled main
scene. The single-sample velocity pass uses matching single-sample prepass depth,
fixing the attachment sample-count validation error. Refraction distortion is
bounded locally, and water marks itself reactive so neither scene temporal path
reprojects it using opaque-bottom depth. Optional cinematic transmission density
is separate from default authored material behaviour. See
[cinematic validation](ANVIL-CINEMATIC.md) for measurements and remaining limits.
The 57.4 FPS average retains the cinematic settings; motion ghosting is not yet
declared fully resolved from static captures.
