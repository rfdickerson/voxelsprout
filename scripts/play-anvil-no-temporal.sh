#!/usr/bin/env bash
# Diagnostic alternative: disable scene history while preserving the 60 FPS profile.
# Water reflection history is unchanged to isolate scene reconstruction.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export ODAI_UPSCALER=off
export ODAI_TAA=0
exec "$script_dir/play-anvil-60.sh" "$@"
