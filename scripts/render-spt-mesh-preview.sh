#!/usr/bin/env bash
# Explicit experimental geometry; not original SpeedTree generation.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export ODAI_SPT_MESH_PREVIEW=1
export ODAI_OBLIVION_TREE_BILLBOARDS=0
exec "$script_dir/render-weynon-cinematic.sh" "$@"
