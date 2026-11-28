# PERF-004 visual checks — not accepted

Checked on 2026-10-07 using optimized binaries and the pinned TR 25.08.12 /
Tamriel Data 25.05 profile A. Inventory/preparation coverage remains as reported
in [the terrain coverage audit](PERF-004-terrain-coverage.md). Visual acceptance
does not pass.

## Long-range checks

The current TES3 path is a fixed offline terrain preview. Its cooker rejects
disagreeing shared source LAND edges rather than publishing cracked terrain.
Both selected mainland regions fail at 8 and 16 cells:

| Region / center | Radius | Height cells | Shared edges | Mismatched edges | Maximum height disagreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old Ebonheart / (7,-19) | 8 | 281 | 528 | 2 | 16 |
| Old Ebonheart / (7,-19) | 16 | 944 | 1,820 | 19 | 160 |
| Akamora / (30,-11) | 8 | 289 | 544 | 18 | 4,408 |
| Akamora / (30,-11) | 16 | 941 | 1,814 | 53 | 4,408 |

Counts and offending coordinate pairs were independently checked by decoding
the winning source VHGT records. The largest Akamora mismatch is between
(27,-10) and (27,-9); both records come from TR_Mainland.esm. Old Ebonheart's
8-cell maximum is between (5,-16) and (6,-16), also within TR_Mainland. These
are source disagreements, not introduced by the reducer. An explicit edge
policy is still required; blindly averaging these authored heights is not
established as correct.

The preview cooker caps its region at 16 cells. No 32-cell visual capture or
runtime distance/error selection, activation handoff, eviction/revisit or
worldspace-transition check is available. Failed long-range cooks produced no
scene and were not bypassed or treated as successful captures.

## Limited diagnostic captures

A 3x3 Old Ebonheart preview spanning (6,-20)..(8,-18) has twelve matching shared
edges, with zero source height disagreement. Its center cell uses full detail;
six surrounding cells use stride two, while two retain full detail because
their reduction error exceeds the preview's 128-unit height limit. A matching
full-detail control uses the same region, profile and camera route.

Both captures contain 120 frames at 20 fps over an above-terrain approach and
retreat across the fixed detail boundary. The camera stays at height 5,500;
the highest source terrain post in the region is 3,640. Render settings are
balanced/native TAA, render scale one, a 768x432 logical window and the actual
1536x864 native-DPI framebuffer. A separate full-detail two-cell Akamora control
captures the region around the largest mismatch.

Reviewed contact sheets and native-size sampled Old Ebonheart frames show no
obvious persistent internal crack at the sampled boundary. Terrain texture
patterns and broad shape remain similar to the full-detail control. The control
includes additional static objects because its playable-detail ring is larger;
this is not a pixel-identical material comparison. The deliberately small
region's outer cut boundary is visible, so these images do not establish horizon
coverage or coastline quality. Sampled stills do not certify temporal flicker,
z-fighting or every frame of the sequence.

The Akamora control shows substantial authored rock geometry around the boundary.
It does not establish whether the source disagreement is exposed during ordinary
travel. The cooker also reports unsupported waterfall particle/effect meshes.
Do not infer that a 4,408-unit source disagreement is necessarily a visible crack
of that height, or that height reconciliation alone is sufficient.

The first Old Ebonheart sequence used a low camera and mismatched tour/capture
timesteps; it entered terrain and is excluded from the review. Its raw evidence
is retained separately as `ebonheart-low-altitude-*`.

All three successful rendering runs completed with the Vulkan validation layer
requested, no validation errors in retained logs, and the renderer's clean image
handle shutdown check. The corrected preview and control each retain all 120
PPM frames. This is diagnostic evidence, not a PERF-004 visual pass.

## Local evidence and reproduction

Ignored `captures/perf004-visual/` retains cook/render logs, scenes and their
manifests, raw sequences, camera routes, `source-edge-audit.json`, annotated
contact sheets and `review.json` with executable/evidence hashes. Principal
review images are `ebonheart-control-comparison.png`, `ebonheart-contact.png`
and `akamora-boundary.png`. Assets and derived scenes remain local.

Example failing long-range command:

```bash
./build-linux-relwithdebinfo/odai_bethesda_cooker --profile captures/tr-certification/profile-A.json captures/perf004-visual/ebonheart-r8.bin --worldspace Vvardenfell -1 -27 15 -11 --terrain-preview 7 -19 1
```

The diagnostic preview uses bounds `6 -20 8 -18` and `--terrain-preview 7 -19 0`;
the full-detail control uses those bounds and `--terrain-preview 7 -19 1`.
Render the retained route with `--flythrough 6 --capture-seq <existing-directory>
20 6`, without `ODAI_TOUR_FIXED_DT`: capture already supplies a fixed 1/20-second
step. Use `ODAI_WINDOW_SIZE=768x432`, `ODAI_RENDER_SCALE=1`, `ODAI_FNV_NOHUD=1`,
`ODAI_RENDER_FAR=300000`, `ODAI_FNV_HOUR=14`, `--quality balanced`, and the Vulkan
validation layer. Do not force a smaller render extent.

PERF-004 remains Partial. Required next work is an authored-edge policy, a
runtime distant terrain path with safe handoff, and complete matching 8/16/32-cell
stationary and motion captures with ordinary-travel and worldspace checks.
