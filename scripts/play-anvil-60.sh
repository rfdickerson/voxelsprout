#!/usr/bin/env bash
# Local legacy Anvil playtest profile; Aether itself is still headless.
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"
engine_binary=${ODAI_ANVIL_BINARY:-$repo_root/build-linux-relwithdebinfo/odai}
if [[ ! -x "$engine_binary" ]]; then
    echo "Missing optimized legacy runtime: $engine_binary" >&2
    exit 1
fi
export ODAI_WINDOW_SIZE=${ODAI_WINDOW_SIZE:-1280x720}
export ODAI_RENDER_SCALE=${ODAI_RENDER_SCALE:-0.75}
export ODAI_MAX_FPS=${ODAI_MAX_FPS:-60}
export ODAI_PERF_OVERLAY=${ODAI_PERF_OVERLAY:-1}
args=(--showcase oblivion-anvil-harbor --no-resume --hour 14 --weather Clear --quality balanced)
# The optional local repair overlay contains user-provided content, not repo assets.
if [[ -d captures/anvil-tes4/repairs/overlay ]]; then
    args+=(--mod captures/anvil-tes4/repairs/overlay)
fi
exec "$engine_binary" "${args[@]}" "$@"
