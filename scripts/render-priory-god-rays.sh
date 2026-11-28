#!/usr/bin/env bash
# Backlit variant using the renderer's shadow-tested volumetric sun shafts.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export ODAI_FNV_SHAFTS=${ODAI_FNV_SHAFTS:-1}
export ODAI_FOG_DENSITY=${ODAI_FOG_DENSITY:-0.00008}
export ODAI_FOG_SCATTER=${ODAI_FOG_SCATTER:-1.5}
# TAA reconstruction retains native output; budget for the volumetric pass.
export ODAI_RENDER_SCALE=${ODAI_RENDER_SCALE:-0.7}
exec "$script_dir/render-priory-showcase.sh" --hour 8.5 "$@"
