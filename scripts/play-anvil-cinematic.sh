#!/usr/bin/env bash
# Optional late-afternoon look; retains the separate 60 FPS baseline profile.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export ODAI_MSAA=1
# Twice the width/height of the balanced profile, with a spatial reflection blur.
export ODAI_WATER_REFLECTION_DIVISOR=2
export ODAI_WATER_REFLECTION_BLUR_PIXELS=${ODAI_WATER_REFLECTION_BLUR_PIXELS:-1.5}
export ODAI_TAA=1
export ODAI_UPSCALER=temporal
export ODAI_WATER_DEBUG=0
export ODAI_WATER_TRANSMISSION_DISTANCE=${ODAI_WATER_TRANSMISSION_DISTANCE:-48}
# Existing depth-aware outdoor lens: broad focus, restrained near blur.
# Set to 0 to retain the fully sharp cinematic view.
export ODAI_FNV_WALK_DOF=${ODAI_FNV_WALK_DOF:-1}
# Gentle outdoor aerial perspective; 0 restores the authored visibility.
export ODAI_DISTANCE_HAZE_FAR=${ODAI_DISTANCE_HAZE_FAR:-80000}
export ODAI_FNV_COLOR_LOOK=cinematic
export ODAI_FNV_LIGHT_WEIGHT=0.8
export ODAI_FNV_DIFFUSE_WRAP=0.08
export ODAI_FNV_AMBIENT_SCALE=0.55
export ODAI_FNV_SUNLIGHT_SCALE=1.30
export ODAI_FNV_DAYTIME_LOCAL_LIGHT_SCALE=0.15
export ODAI_FNV_AO=xegtao
# Evaluate AO at half width/height and use the existing edge-aware upsample.
export ODAI_AO_DOWNSCALE=${ODAI_AO_DOWNSCALE:-2}
export ODAI_FNV_AO_RADIUS=180
export ODAI_FNV_AO_BIAS=24
export ODAI_FNV_AO_INTENSITY=1.8
export ODAI_FNV_AO_FINE=0.28
export ODAI_FNV_EXPOSURE_RANGE=0.35,1.25
export ODAI_FNV_EXPOSURE_KEY=0.12
export ODAI_SHADOW_FAR_RESOLUTION=2048
export ODAI_PERF_OVERLAY=${ODAI_PERF_OVERLAY:-0}
exec "$script_dir/play-anvil-60.sh" --hour 17 "$@"
