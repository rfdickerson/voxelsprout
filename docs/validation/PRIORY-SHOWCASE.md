# Priory showcase preset

`scripts/render-priory-showcase.sh` is an optional presentation profile for the
preserved playable runtime. It uses existing renderer features; no shaders,
format semantics or global quality defaults are changed.

The composition puts the chapel left of center and the curving road, trees and
resident NPC in the foreground. The distant forest remains visible at the right;
the Imperial City is occluded from this ground-level position.

The preset adds screen-space indirect lighting at 0.25 strength to the cinematic
profile, enables both GI gates, broadens the depth-of-field focus range and halves
its blur radius, and reduces atmospheric haze by extending its far distance.
It retains TAA without MSAA, half-resolution XeGTAO, warm late-afternoon sunlight,
cinematic grading, distant scenery and the experimental near-tree mesh preview.
This is not full SpeedTree parity or a new physically based lighting model.

## Capture and verification

```sh
ODAI_BENCHMARK_CSV=1 ODAI_FRAME_STATS_CSV=/tmp/priory.csv \
  scripts/render-priory-showcase.sh --screenshot /tmp/priory.ppm 360
```

The equivalent environment settings were executed with the existing renderer
binary and user-provided Oblivion assets. The 2133x1200 screenshot was inspected;
render scale was 0.75. Over frames 180–359:

- Median frame interval: 16.6676 ms (~60 FPS); 95th percentile: 16.6925 ms.
- Median GPU time: 16.26245 ms; 95th percentile: 17.9696 ms.
- Median screen-space GI pass: 0.189792 ms, confirming the pass actually executed.

This stationary sample is not a guarantee for traversal or loading. The GPU has
little spare headroom. Screen-space lighting cannot recover offscreen geometry.
Sun shafts remain disabled; this shot does not establish volumetric lighting.

`bash -n scripts/render-priory-showcase.sh` passed. No C++ or shader implementation
changed, so unit tests and sanitizers were not rerun for this profile iteration.
Screenshots and original game assets are not committed.

## God-ray variation

`scripts/render-priory-god-rays.sh` enables the existing shadow-tested volumetric
sun-shaft raymarch. It uses morning backlighting (08:30), fog density 0.00008 and
scattering 1.5 so the chapel and canopy interrupt the illuminated mist. The evening
preset remains unchanged. These are optional presentation values, not authored
weather compatibility changes. Override the hour with a trailing `--hour` option.

The final capture used native 2133x1200 output with TAA and 0.70 internal render
scale. Over frames 180–359, median frame interval was 17.916 ms (~56 FPS), p95
20.5451 ms; median GPU time 17.54475 ms, p95 19.6964 ms. The sun-shaft pass itself
measured 1.536825 ms median. At the previous 0.75 scale the morning capture ran
at about 52 FPS. This preset is close to, but does not maintain, 60 FPS.

The rendered screenshot was inspected. The beams are soft and view-dependent;
front-lit evening geometry gives much weaker visible scattering. No motion or
all-weather quality claim is made. `bash -n` passed for the new script; no C++ or
shader source changed, and unit tests/sanitizers were not rerun.

```sh
scripts/render-priory-god-rays.sh --screenshot /tmp/priory-god-rays.ppm 360
```
