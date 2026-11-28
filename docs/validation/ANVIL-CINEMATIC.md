# Optional cinematic Anvil profile

Run `scripts/play-anvil-cinematic.sh`. This uses the existing legacy runtime's
controls, preserves the original 60 FPS profile, and does not change game data or
compatibility defaults. Added on 2026-11-28 for the requested cinematic shot.

The profile selects 17:00 Clear weather, a cinematic grade with gentle warm
highlights/cool shadows, lower ambient fill (0.55), restrained diffuse wrap (0.08),
stronger sunlight (1.30), and 80% authored weather-light color weighting. Exposure
is bounded to preserve pale stone detail. XeGTAO uses a tighter 180-unit radius,
1.8 intensity and 0.28 fine scale; far-shadow resolution is 2048.
AO now evaluates at half width/height with the existing edge-aware upsample.
ODAI_AO_DOWNSCALE=1 restores the previous denser AO evaluation.
TAA/temporal reconstruction is enabled and MSAA is disabled (1 sample). Internal scale
remains 75%, output/UI remains native, and the deadline cap remains 60 FPS.

The initial full-color-weight capture was visually inspected and adjusted to 80%
weather-light color weight to restrain strong blue/orange separation. The final
profile is a stylistic option, not an assertion about original Oblivion rendering.
Use additional `--hour` / `--weather` arguments for another setup. The performance
overlay defaults off for a clean shot; `ODAI_PERF_OVERLAY=1` enables it.

The current profile doubles planar target width/height versus balanced quality:
800x450 at the measured 1600x900 render extent (four times the reflection pixels).
ODAI_WATER_REFLECTION_DIVISOR=2 selects this resolution. A normalized 3x3
binomial blur uses 1.5 reflection-texel spacing after the reflection temporal
resolve, when water samples the result. It smooths colour only, preserving the
resolve depth/confidence data. ODAI_WATER_REFLECTION_BLUR_PIXELS=0 disables the
blur; finite values up to 4 are supported. The engine default remains unblurred.

The previous 4x MSAA configuration remains supported. Planar reflections use
dedicated single-sample opaque, blended and sky
pipelines alongside the 4x MSAA main scene. This avoids multisampling the
secondary view and keeps its existing temporal resolve. A separate full-resolution
single-sample depth prepass supplies velocity and refraction; the MSAA main depth
cannot be attached to the single-sample velocity target.

Water marks scene HDR alpha as reactive (-16, surviving mixed 4x MSAA coverage).
Native TAA and temporal upscaling reject history for those pixels and invalidate
their history alpha. The upscaler also rejects history footprints touching
previously reactive pixels. Opaque-bottom depth cannot correctly reproject the
water surface or its reflections. TAA stays enabled elsewhere; water retains
spatial reconstruction and the independent planar reflection resolve.
This may expose some water shimmer instead of temporal trails.

Refraction uses a local Snell-direction distortion bounded to eight render pixels,
with depth-aware colour taps. It no longer searches far along a ray into unrelated
foreground geometry. This is a conservative screen-space approximation; it cannot
recover off-screen or occluded transmission. The cinematic profile additionally
sets ODAI_WATER_TRANSMISSION_DISTANCE=48 for depth-dependent opacity. Set it to 0
to retain authored absorption alone; the engine default is 0.

Validation: optimized build, four focused CPU test suites, ASan/UBSan with leak
detection for water/render policy and TAA policy, and a dedicated 4x MSAA + TAA
planar-reflection GPU fixture. The GPU test checks reflection pixels and a nonzero
reflection-pass timestamp, and fails on Vulkan validation errors. These checks
prove pipeline compatibility and the rejection policy, not that every moving
water artifact has disappeared. The original single-sample GPU smoke also passed.
GI remains disabled for GPU headroom.

Historical cinematic baseline before these water/MSAA fixes:
 30.02 seconds / 1802 recorded frames on Intel LNL. After 120
warmup frames, interval p50/p95/p99 was 16.666/16.703/18.696 ms; maximum 22.957 ms.
GPU p50/p95/p99 was 13.809/17.707/19.989 ms. This is near-60 pacing with occasional
misses, not a locked 60. The requested 4x MSAA and higher AO/shadow quality were
retained rather than silently reducing them. Runtime logs confirm msaaSamples=4,
temporal upscaling at 1600x900 with 2133x1200 output, and requested lighting scales.
The final still was visually inspected: stronger warm directional light and cool
shade, readable timber/stone texture and contact shadowing. Local output:
`captures/anvil-cinematic/harbor.png`; timing CSV/summary sit alongside it.

## Water/MSAA follow-up measurement

2026-11-28, same saved harbor camera, Intel LNL, 30.02 seconds. Runtime summary
after its 30-frame warmup: 57.42 FPS average. Excluding the first 120 CSV rows,
frame interval p50/p95/p99 = 16.671/23.243/27.576 ms; max 40.160 ms.
GPU p50/p95/p99 = 15.217/22.475/26.537 ms. Planar reflection GPU median was
0.961 ms. Main render remains 1600x900, output 2133x1200, reflection 400x225.
This is close to 60 on average, with visible tail spikes; it is not locked 60.
Presentation-completion feedback timed out, so these are application frame
intervals, not compositor-confirmed display timing.

The final still was inspected at the saved camera. Lighting/grade is preserved;
water has visible planar geometry and no broad displaced boat copy. Coarse
reflection silhouettes remain visible, and a still cannot verify motion trails.
The reactive-history fix needs a user camera-pan check before calling the
reported ghosting fully resolved. No AO, shadow, render-scale or AA reductions
were made to obtain this measurement.

Evidence: captures/anvil-cinematic/water-msaa4.png and
water-msaa4-performance.csv/.json. GPU validation with 4x MSAA + TAA passed in
13.61 seconds with no validation errors; focused CPU tests 4/4 passed; both
focused ASan/UBSan executables passed with leak detection enabled.

## TAA-only, higher-resolution blurred reflections (2026-11-28)

The requested current configuration removes MSAA and raises the reflection target
from 400x225 to 800x450. Cinematic lighting, grading, AO and the 75% main render
scale are unchanged. The spatial reflection blur is enabled at 1.5 texels.
The final capture was inspected: reflection contours are smoother and the warm
sun/cool shade look is retained. Water still rejects invalid opaque-depth history.

Optimized build and four focused CPU suites passed. The original Vulkan smoke
fixture passed with blur=1.5 and reflection divisor=2 in 23.11 seconds; its log
contained no Vulkan validation errors. Water SPIR-V validation passed.
No new sanitizer run was performed for this shader/presentation change.

A 30-second saved-camera run averaged 53.13 FPS after the runtime warmup.
Excluding 120 CSV rows, frame interval p50/p95/p99 =
16.681/29.934/40.973 ms; GPU = 15.505/28.171/38.728 ms.
Reflection GPU median = 2.012 ms. This does not maintain a locked 60 FPS.
Presentation feedback remains unavailable after timeout; frame intervals measure
application pacing. Evidence: captures/anvil-cinematic/water-taa-blur.png and
water-taa-blur-performance.csv. These are measurements of this configuration,
not a claim that MSAA removal alone caused the difference.

## AO performance adjustment (2026-11-28)

Only the cinematic profile's AO downscale default changed from 1 to 2. The
existing depth/normal-aware reconstruction preserves AO boundaries; intensity,
radius, lighting, grade, 800x450 reflection target, reflection blur, TAA, and water
reactive-history rejection are unchanged. The same-camera still was inspected;
the cinematic look is retained, with reduced AO sampling as the quality tradeoff.

Completed 30-second run: 60.002 FPS runtime average. After 120 CSV rows,
interval p50/p95/p99 = 16.666/16.709/16.783 ms. GPU =
13.435/16.526/17.902 ms; AO median 0.350 ms versus 1.585 ms in the preceding
AO-downscale-1 run. This is not a guarantee that every frame fits 16.67 ms.
A requested 60-second follow-up ended with signal 15 (exit 143) after 26.83
recorded seconds; it is not counted as a completed minute-long test.
That partial recording averaged 59.89 FPS, p99 17.63 ms.

A completed 30-second slow-pan run (ODAI_FNV_BENCH=1, SPEED=1, TURN=400:
approximately 1 degree/second with 1 unit/second translation) averaged 56.39 FPS;
runtime p50/p95/p99 = 16.671/25.227/27.680 ms. Stationary pacing is back near
60, but moving-camera stability still falls short of locked 60. Water history
and reflection update cadence were not altered to obtain these savings.
No new claim of motion-ghosting elimination is made from the still capture.

Four focused CPU suites passed, shell syntax and diff checks passed. No C++ or
shader changes, rebuild or new sanitizer run were needed for this profile-only
adjustment. Evidence is in captures/anvil-cinematic/water-taa-ao2.png and
water-taa-ao2-{performance,long,pan}.csv.

## Subtle outdoor depth of field

The cinematic launcher defaults `ODAI_FNV_WALK_DOF=1`; setting it to `0`
disables this optional lens. The existing depth-aware tone-map gather uses a
1500-unit focus distance, a 1000-unit far falloff, a gentle 0.25 near-blur scale
and a maximum radius of 2 pixels at 1080p (scaled with framebuffer height).
Dialogue retains its speaker focus and restores outdoor focus afterward. This
is fixed broad focus, not autofocus. UI is composited afterward and stays sharp.
The lens initializes at startup so stationary screenshot mode also receives it.
TAA, planar reflections and the cinematic grade keep their existing settings.

Validation: launcher syntax and `odai` build passed; imported rendering policy
and Vulkan smoke tests passed (GPU smoke 19.06 seconds). Matching on/off Anvil
captures confirmed a softer static wall region (mean adjacent-pixel edge measure
8.63 enabled versus 10.24 disabled); the native HUD stayed visually sharp.
Capture comparison used pixels x=1500..1999, y=100..349 at 2133x1200, away from
foliage and the discovery overlay. No shader or resource layout changed, and
sanitizers were not rerun for this profile/application-setting change. Sustained
frame pacing with the effect remains unmeasured.

## Gentle distance haze

The cinematic profile sets `ODAI_DISTANCE_HAZE_FAR=80000` in world units.
This optional visibility override feeds the existing surface/water aerial
perspective and height-fog density together. Weather/time-of-day colors remain
unchanged, and authored interior lighting excludes the override. It adds no
shader samples, render passes or temporal history. Nearby surfaces retain much
more contrast than distant scenery through the existing exponential extinction.

Set `ODAI_DISTANCE_HAZE_FAR=0` to restore authored visibility; smaller positive
values strengthen haze. Valid overrides begin at 1000 and cap at 1000000 units;
malformed, non-finite and smaller values leave the original distance intact.
This is a cinematic appearance option, not a change to original weather records.

Validation: `odai` and Vulkan smoke target built; launcher syntax and imported
rendering policy tests passed. Vulkan smoke passed with the 80000-unit override
active (20.76 seconds), including water and relief fixtures. The Anvil tree-camera
capture was visually inspected: distant masonry gains mild haze, foreground
roof/rigging remain distinct, and HUD stays sharp. Sustained 60 fps was not
remeasured. No shader/resource changes or new temporal history were introduced;
sanitizers were not rerun for this scalar configuration change.

## Chapel-focused Weynon Priory variant

Run `scripts/render-weynon-cinematic.sh --screenshot /tmp/weynon.ppm 360`.
This reuses the cinematic profile with a slightly left/forward camera placement,
160000-unit visibility (less courtyard haze), 0.5 ambient color saturation,
3000-unit focus distance and a 1-pixel maximum blur radius at 1080p. The renderer
retains ambient luminance while reducing its tint; sunlight and weather source
records are untouched. The chapel is clearer and the original Anvil defaults
remain unchanged. The forest showcase grounds the camera after loading, so final
height can differ from the requested initial height.

Optional controls: `ODAI_FNV_WALK_DOF_FOCUS` (0.5..5000),
`ODAI_FNV_WALK_DOF_RANGE` (0.5..1000), `ODAI_FNV_WALK_DOF_RADIUS` (0..10),
`ODAI_FNV_AMBIENT_SATURATION` (0..1). Invalid/non-finite values use defaults.
Lens controls apply both at startup/capture and after dialogue; ambient saturation
applies only to weather-derived lighting. Focus remains fixed rather than autofocus.
