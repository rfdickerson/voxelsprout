# Oblivion distant terrain

## Scope and source evidence

This change connects the preserved legacy renderer to the user's locally
installed Oblivion (2006) terrain LOD assets. No external implementation was
copied, no dependency was added, and no proprietary fixture or capture is committed.

Read-only inspection of `Oblivion - Meshes.bsa` found the numeric naming scheme
`meshes/landscape/lod/<decimal-WRLD>.<corner-X>.<corner-Y>.32.nif`.
Tamriel WRLD `0x3c` becomes decimal `60`; zero coordinates are spelled `00`.
For example, `60.-32.00.32.nif` has 12,210 vertices and 24,031 triangles, UVs in
[0,1], no diffuse texture property, and world-coordinate bounds
(-131072, 0, -512) to (0, 131072, 36832). This verifies that adding Skyrim's
tile-corner translation would move it twice.

`Oblivion - Textures - Compressed.bsa` contains the matching
`textures/landscapelod/generated/60.-32.00.32.dds`. The importer explicitly binds
that diffuse when converting this TES4 set, retains the source paths, applies
only the established Z-up to Y-up basis change, and fails visibly on invalid or
missing required diffuse data. The separate `_fn.dds` convention is not interpreted
in this slice. Existing archive/loose-file resolution precedence remains in use.

## Runtime policy

Only tier 32 is accepted for this set. At most a 3x3 tile window is loaded;
nearby detailed cell residency remains unchanged. The Weynon cinematic profile
sets the far plane to 160,000 units, matching its existing haze range. Terrain
remains ordinary neutral mesh geometry, with no additional rendering pass.

The near-detail hole is rebuilt after streaming settles, using the current
load-radius square. Fully covered triangles are removed; boundary triangles
remain, sunk by 96 units. Oblivion decoding, DDS loading and packing run on the
existing job pool, with one outstanding terrain request. Camera-cell or residency
generation changes discard stale results. App destruction drains workers before
releasing the immutable asset source. Publication remains on the render thread;
this is not a guarantee of hitch-free traversal. Source geometry is still coarse
and the overlap is not a morphing/stitching solution.

## Verification

Synthetic regression coverage in `odai_bethesda_import_tests` checks the numeric
path convention, negative-cell alignment, tier rejection, baked diffuse binding,
world-space placement, mesh/texture provenance, missing textures, malformed NIFs
and retention of their source-specific diagnostics. The fixtures are generated
in memory and redistributable.

Executed locally on 2026-11-28:

- `CCACHE_DIR=/tmp/aether-ccache cmake --build build-linux-relwithdebinfo --target odai odai_bethesda_import_tests --parallel 4`: passed. Existing unrelated compiler warnings remain.
- `ctest --test-dir build-linux-relwithdebinfo -R '^odai_bethesda_import_tests$' --output-on-failure`: 1/1 passed.
- Focused GCC C++23 ASan+UBSan build of the same `testLandLodTilePaths` and
  `testOblivionDistantTerrain` cases, linking instrumented `land_lod.cc`,
  `nif_scene.cc`, `kf_animation.cc` and `dds.cc`: passed with leak detection and
  halt-on-error enabled. This is focused CPU coverage, not a full renderer
  sanitizer run.
- Final GPU capture: `/tmp/aether-terrain-verified.png` (2133x1200). Turning
  from the chapel toward the valley (yaw 60, pitch -4) shows the authored
  mountain silhouettes through the trees. The original chapel angle faces
  lower terrain largely occluded by the local ridge.
- The capture loaded 9 tiles / 208,761 source triangles / 9 textures and removed
  271 triangles covered by detailed LAND. CPU preparation took 85.3 ms in the
  worker; initial render-thread publication took 31.4 ms. Publication can still
  cause a brief loading hitch.
- A 360-frame stationary capture using the unchanged cinematic/TAA profile,
  measured after the build completed, gave a median frame interval of 16.669 ms
  (~60 FPS), p95 20.463 ms and maximum 22.794 ms over frames 120–358. Median GPU
  time was 16.426 ms. This short sample is close to 60, not a locked-60 traversal
  guarantee. An earlier run overlapped compilation and is excluded from this
  final measurement.

Capture command (the script retains its usual haze and quality defaults):

```sh
ODAI_FNV_YAW=60 ODAI_FNV_PITCH=-4 ODAI_BENCHMARK_CSV=1 \
ODAI_FRAME_STATS_CSV=/tmp/aether-terrain-verified-perf.csv \
scripts/render-spt-mesh-preview.sh \
  --screenshot /tmp/aether-terrain-verified.ppm 360
```

ASan/UBSan compilation used `-O0 -g1 -UNDEBUG -fsanitize=address,undefined
-fno-omit-frame-pointer -fno-sanitize-recover=all -ffunction-sections
-fdata-sections`, with `-Wl,--gc-sections`. A temporary harness included the
existing test source with its full-suite `main` renamed and called only the two
LOD test functions. All sources reached by those cases were instrumented.

