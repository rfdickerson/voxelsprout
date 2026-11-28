# Oblivion distant trees and buildings

## Policy and provenance

The legacy playable adapter assembles distant scenery from **resolved REFRs**,
using the existing merged cell index and load order. Deleted overrides, moved
references, worldspace ownership and initial enable-parent chains are preserved.
This avoids treating the shipped `.lod` files' load-order-dependent FormIDs as
current placements after mods alter the content. Runtime script-driven changes
outside resident detail are not synchronized in this slice.

Buildings use only TES4 STAT placements with the REFR `0x8000` Visible When
Distant flag and an existing sibling `_far.nif`. There is no full-resolution
building fallback. TREE placements use the existing authored per-species DDS
billboard converter and TREE BNAM dimensions, with four triangles per tree.
Crossed cards, base-centered pivot and whole-image UVs remain an approximation;
this does not establish original SpeedTree billboard-orientation parity.

Reference IDs, load-order-independent identities, chosen model paths and texture
paths remain in the neutral scene. Only generated packed draw ranges are batched;
source instances are retained. No original game data or screenshots are committed.

## Source evidence and licensing

Read-only inventory of the user's Oblivion archives found 130 `_far.nif` meshes,
9,889 `.lod` files and 118 tree billboard DDS textures. The existing NIF, DDS,
plugin and asset-resolution implementations are reused; no external code was
copied and no dependency was added.

Sources consulted for format/policy facts:

- [Construction Set VWD tutorial](https://cs.uesp.net/wiki/Visible_When_Distant_Tutorial):
  requires the distant-placement flag and sibling `_far.nif`. Search-index text
  was available; direct retrieval returned HTTP 403.
- [Wrye Bash distant LOD notes](https://github.com/wrye-bash/wrye-bash/wiki/%5Bdev%5D-Distant-LOD):
  `.lod` placement tables contain absolute, load-order-dependent FormIDs.
- [Wrye Bash record flag notes](https://github.com/wrye-bash/wrye-bash/wiki/%5Bdev%5D-Record-Header-Flags/a9447b2141dfc07e72f0caf7a682cfef69604111):
  VWD flag documentation; TES4 placement use was also checked against local data.

These are factual references only, not a licensing decision to incorporate their
implementations or prose. Original models/textures remain user-provided assets.

## Cost and handoff

Default tree range is 16 cells from the camera, buildings 32 cells; both are
bounded at 32. Textures are capped at 256 pixels and the scene at 100,000
references; exceeding the reference budget produces an explicit diagnostic.
Only immutable source data is read by one outstanding job on the
existing pool. Generation/cell checks discard stale results. The renderer keeps
the previous chunk during preparation, then replaces it on publication. Uploads
can still hitch; a moving-camera fade or incremental publication is not implemented.

The handoff snapshots **actual renderer residency**, including retained and pinned
cells. The TES3-only gameplay residency set must not be used for TES4. Detailed
source cells and detailed destination coordinates suppress their far placements;
near trees retain the existing mesh path. Only compatible nonblended, unanimated
draws with identical pipeline flags and thresholds are combined within spatial
pages. Distant trees use the existing tree-LOD material flag. The far scene is not
registered with collision, navigation, actors, lights or physics.

Runtime controls:

- `ODAI_OBLIVION_DISTANT_OBJECTS=0`: diagnostic comparison with terrain only.
- `ODAI_OBLIVION_DISTANT_TREE_RADIUS=0..32`: tree range (default 16).
- `ODAI_OBLIVION_DISTANT_OBJECT_RADIUS=0..32`: building range (default 32).

Sparse authored coverage remains: unflagged buildings, missing far meshes, other
base types, distant water and inherited worldspaces are unsupported. Failed
models/textures are reported rather than replaced with invented geometry.

## Verification

Synthetic tests cover model path selection, flags, initial enable chains,
nonfinite transforms, range bounds, near/far exclusion, compatible page batching,
and preservation of provenance. An end-to-end synthetic two-plugin fixture checks
that a moved building uses the winning transform, a deleted reference disappears,
an unchanged master tree survives, and the scene contains no simulation payload.

Executed verification:

- Built `odai` and `odai_bethesda_import_tests` in `build-linux-relwithdebinfo`.
- `ctest --test-dir build-linux-relwithdebinfo -R '^odai_bethesda_import_tests$'
  --output-on-failure`: 1/1 passed (0.05 seconds).
- A focused ASan/UBSan executable ran the distant-selection/batching and initial
  enable-parent regression cases with leak detection and halt-on-error enabled:
  exit 0, no diagnostics. This does not claim sanitizer coverage of the full
  scene builder or GPU renderer.
- Captured the Weynon landscape using the experimental near-tree mesh profile,
  TAA, no MSAA and unchanged cinematic lighting, haze and reflection settings.
  The corrected near/far handoff retains nearby meshes. An elevated capture
  also checks distant architecture beyond the forest.

The populated scene contains 23,763 distant trees and 597 VWD placements,
215,132 triangles and 344 batched draws. Background CPU preparation took 856 ms;
initial publication took 40.6 ms, so this is not hitch-free streaming. Two
authored far models are absent and explicitly skipped:

- `architecture\castle\skingrad\skcastlebannerstatic01_far.nif`
- `architecture\skingrad\skingradbridgetopblank_far.nif`

All available selected models decoded; no texture failures were reported.

Controlled stationary captures used the same camera (yaw 60, pitch -4), native
2133x1200 output, 0.75 render scale, and frames 180–478 of a 480-frame run. No
compilation ran during measurement. Median and 95th-percentile frame intervals
include presentation pacing; GPU timings are measured separately.

| Measurement | Distant scenery off | Distant scenery on |
| --- | ---: | ---: |
| Median frame interval | 16.67 ms (~60 FPS) | 17.74 ms (~56 FPS) |
| 95th-percentile frame interval | 19.38 ms | 21.45 ms |
| Median GPU time | 15.82 ms | 17.16 ms |

The added median GPU cost is approximately 1.34 ms. This remains close to 60 FPS
in this view but does not establish a locked 60 FPS or moving-camera performance.

Reproduce the ground capture, using legally obtained local data and the launch
script's existing asset configuration:

```sh
ODAI_FNV_YAW=60 ODAI_FNV_PITCH=-4 ODAI_BENCHMARK_CSV=1 \
ODAI_FRAME_STATS_CSV=/tmp/aether-distant-scenery-perf.csv \
scripts/render-spt-mesh-preview.sh \
  --screenshot /tmp/aether-distant-scenery.ppm 480
```

Repeat with `ODAI_OBLIVION_DISTANT_OBJECTS=0` for the terrain-only comparison.
Captures, timing CSVs and original assets remain outside the repository.
