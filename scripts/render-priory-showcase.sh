#!/usr/bin/env bash
# Optional real-time priory portrait using the existing cinematic renderer.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export ODAI_FNV_YAW=${ODAI_FNV_YAW:-17}
export ODAI_FNV_PITCH=${ODAI_FNV_PITCH:-2}
# Both gates are needed: the balanced profile otherwise disables the GI pass.
export ODAI_GI=${ODAI_GI:-on}
export ODAI_FNV_EXTERIOR_GI=${ODAI_FNV_EXTERIOR_GI:-on}
export ODAI_FNV_GI_STRENGTH=${ODAI_FNV_GI_STRENGTH:-0.25}
# Keep the chapel and road readable, with only a restrained lens softness.
export ODAI_FNV_WALK_DOF_RANGE=${ODAI_FNV_WALK_DOF_RANGE:-2200}
export ODAI_FNV_WALK_DOF_RADIUS=${ODAI_FNV_WALK_DOF_RADIUS:-0.5}
export ODAI_DISTANCE_HAZE_FAR=${ODAI_DISTANCE_HAZE_FAR:-200000}
exec "$script_dir/render-spt-mesh-preview.sh" "$@"
