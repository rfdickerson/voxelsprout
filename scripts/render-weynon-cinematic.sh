#!/usr/bin/env bash
# Chapel-focused variation of the optional cinematic profile.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export ODAI_FNV_SPAWN_POS=${ODAI_FNV_SPAWN_POS:--57900,13550,-87550}
export ODAI_FNV_YAW=${ODAI_FNV_YAW:-10}
export ODAI_FNV_PITCH=${ODAI_FNV_PITCH:-4}
export ODAI_FNV_NOHUD=1
# Let authored distant terrain reach the same range as the atmospheric haze.
export ODAI_RENDER_FAR=${ODAI_RENDER_FAR:-160000}
export ODAI_DISTANCE_HAZE_FAR=${ODAI_DISTANCE_HAZE_FAR:-160000}
export ODAI_FNV_AMBIENT_SATURATION=${ODAI_FNV_AMBIENT_SATURATION:-0.5}
export ODAI_FNV_WALK_DOF_FOCUS=${ODAI_FNV_WALK_DOF_FOCUS:-3000}
export ODAI_FNV_WALK_DOF_RANGE=${ODAI_FNV_WALK_DOF_RANGE:-1000}
export ODAI_FNV_WALK_DOF_RADIUS=${ODAI_FNV_WALK_DOF_RADIUS:-1}
exec "$script_dir/play-anvil-cinematic.sh" --showcase oblivion-great-forest "$@"
