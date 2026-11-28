# WORLD-004: Open Anvil validation

Status: Partial. The Anvil preview composes AnvilWorld with Tamriel through the
existing imported-scene path. This is an engine-side composition policy, not an
Open Cities mod installation or certification of all Oblivion cities.

## Implementation and route

`assets/profiles/oblivion-open-anvil.json` selects AnvilWorld, suppresses the
inventoried parent city proxy and paired exterior teleport gates, and excludes
the baked door surface in the gatehouse model. A bounded model-space aperture
also removes wall faces that seal the passage. Polygon clipping preserves
winding and interpolates authored UVs, normals and colors before render packing
and fallback collision generation. Independent authored collision is rejected
with a diagnostic rather than silently retained behind the opening.

These are explicit content-policy overrides. Building-interior doors remain;
the source reference/cell index retains its original identities. The cache key
includes shape exclusions and aperture bounds. CMake tracks the packaged policy
to prevent an old staged copy from concealing source edits.

The requested flight is `assets/tours/anvil_open_city_route.txt`: approach the
main gate, enter its opening, view the cathedral from the west, cross the city,
leave through the western waterfront gate, and finish over the docks. The
eastern gate faces the castle bridge and is not this route's harbor exit.
The separate `anvil_open_city_reload_route.txt` adds departure and re-entry for
residency evidence; it does not change the presentation flight.

## Reproduce locally

Build with the optimized preset after changing content policy:

```bash
cmake --preset linux-vcpkg-relwithdebinfo
cmake --build build-linux-relwithdebinfo --target odai odai_bethesda_import_tests -j 4
ctest --test-dir build-linux-relwithdebinfo --output-on-failure
```

With the documented local repaired-content overlay available:

```bash
env VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
  ODAI_WINDOW_SIZE=768x432 ODAI_RENDER_SCALE=1 ODAI_FNV_NOHUD=1 \
  ODAI_STREAMING_CELL_EVIDENCE=1 \
  ./build-linux-relwithdebinfo/odai --showcase oblivion-anvil-harbor \
  --mod captures/anvil-tes4/repairs/overlay --no-resume --hour 14 --weather Clear \
  --tour-file assets/tours/anvil_open_city_route.txt --flythrough 30 \
  --capture-video captures/world004-open-anvil/city-flight.mp4 30 30
```

Video capture supplies its own fixed timestep. Do not set `ODAI_TOUR_FIXED_DT`
for a 30-fps recording: that flag uses a 60-Hz step and advances only half of
a 30-second route in 900 frames. Extra tour warmup also consumes recorded time.
For an interactive flight, omit `--capture-video` and retain `--flythrough 30`.
`--closed-cities` restores the uncomposed preview for comparison.

Supplemental reload evidence uses a fixed-step still capture:

```bash
env VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
  ODAI_WINDOW_SIZE=768x432 ODAI_RENDER_SCALE=1 ODAI_FNV_LOAD_RADIUS=2 \
  ODAI_STREAMING_CELL_EVIDENCE=1 ODAI_TOUR_FIXED_DT=1 \
  ODAI_TOUR_WARMUP_FRAMES=120 ODAI_FNV_NOHUD=1 \
  ./build-linux-relwithdebinfo/odai --showcase oblivion-anvil-harbor \
  --mod captures/anvil-tes4/repairs/overlay --no-resume --hour 14 --weather Clear \
  --tour-file assets/tours/anvil_open_city_reload_route.txt --flythrough 12 \
  --screenshot captures/world004-open-anvil/reload-end.ppm 960 \
  > captures/world004-open-anvil/reload.log 2>&1
python3 scripts/tes4_route_evidence.py captures/world004-open-anvil/reload.log \
  --output captures/world004-open-anvil/reload-evidence.json
```

Set `LD_LIBRARY_PATH` to the local Vulkan SDK library directory if validation
layers require it. Captures and game/mod content remain local.

## Verified slice and remaining acceptance

- All 70 optimized CTest targets pass, including gate/interior distinction,
  terrain/water composition, source reference identity, excluded-surface
  collision, aperture area/winding and attribute interpolation.
- Focused aperture checks pass Clang AddressSanitizer/UndefinedBehaviorSanitizer.
  Leak detection was disabled because the sandbox's tracing prevents LSan;
  this is not a whole-engine sanitizer run.
- Configured navigation maps were refreshed and all eight navigation checks pass.
- The repaired-profile source asset/assembly audit passes. It is not a strict
  audit of the composed output or an independent approval of repair appearance.
- A fixed main-gate capture shows full-detail city architecture through the
  opening at native 1536x864 framebuffer resolution (768x432 logical, scale 1).
  Source-cell evidence now includes every cell participating in a composed
  residency unit, including AnvilWorld cells, rather than only its parent.
- The final 30-second video contains 900 frames and was reviewed across the
  main-gate entry, cathedral view, roof-clearance flight, western-gate exit and
  docks. The final supplemental run identifies seven AnvilWorld cells and ten
  Tamriel cells resident, evicted and resident again, with a completed/settled
  route and zero missing cells, load failures, parser failures, layer drops or
  Vulkan validation errors. These are camera/residency results, not walking
  or independent visual approval.

Local logs, the flight video, gate/city captures, hashed reload report and
provenance manifest are under `captures/world004-open-anvil/`.

Remaining: normal-input walking across both gates with floor/collision checks;
persistent gameplay-state mutation across composed reload; independent landmark
and gate-override appearance review; strict composed-output asset/suppression
audit; and frame-budget acceptance. Fly-camera travel does not verify walking.
Streaming logs include publication tails above the 1.25-ms PERF-003 routine-frame
allowance; their aggregate worst values do not separate startup from routine
frames and cannot certify that budget. Actor presentation in captures also does
not establish complete actor/NPC compatibility.
