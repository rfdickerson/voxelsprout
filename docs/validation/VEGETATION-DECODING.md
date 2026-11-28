# Vegetation research and decoding validation

Executed November 28, 2026 on the development Linux host. Scope: Phase 1
investigation plus the first, limited Phase 2 decoding change.

| Check | Observed result |
|---|---|
| Aether Debug build + CTest | Passed, 16/16 CTests, 0.41 s test time |
| Aether Release build + CTest | Passed, 16/16, 0.60 s |
| Aether ASan/UBSan build + CTest | Passed, 16/16, 1.65 s; leak detection enabled |
| Focused Catch2 vegetation tests | Passed, 101 assertions in 5 cases |
| Legacy `odai_spt_inspector` build | Passed with existing unrelated legacy warnings |
| Synthetic `odai_spt_corpus` regression | Passed, 1/1, 0.04 s |
| Installed profile SPT corpus | 113 assets, 750,741 bytes, 55.78 ms total tool work |

The sanitizer test run used the normal preset with `detect_leaks=1`; it ran
outside the restricted sandbox so LeakSanitizer could execute. The legacy VFS
corpus executable was tested in RelWithDebInfo, not under sanitizers. The new
wire parser, metadata integration and single-file JSON CLI were sanitizer-tested.
No GPU code changed; Vulkan validation, screenshots and frame-rate measurements
were not run for this headless slice.

The installed corpus report returned **4**, deliberately: 113 unsupported tails,
all beginning at tag 1014, zero known-prefix errors. This is coverage evidence,
not 113 supported trees. The timing is one run including profile/VFS setup and
inspection, before final report serialization; it is not a repeatable performance
benchmark or a gameplay frame-time measurement. The local report is
`/tmp/aether-spt-corpus.json`; it contains machine-specific provenance and is not
committed. No proprietary payload fixtures were added.

Synthetic regression coverage includes signature truncation, unknown versions,
wrong game profiles, unaligned fields, string/field/byte budgets, nonfinite values,
unknown tails containing plausible tags, JSON output and exit codes; TREE arrays,
CNAM's signed integer, malformed/duplicate fields, unknown field retention,
REFR transforms, overrides/deletion/revival and source provenance. VFS tests
exercise a winning mod loose file, then a compressed v103 BSA asset.

Commands:

```sh
cmake --build --preset aether-debug --parallel 4
ctest --preset aether-debug --output-on-failure
cmake --build --preset aether-release --parallel 4
ctest --preset aether-release --output-on-failure
cmake --build --preset aether-sanitize --parallel 4
ctest --preset aether-sanitize --output-on-failure
CCACHE_DIR=/tmp/aether-ccache cmake --build build-linux-relwithdebinfo --target odai_spt_inspector --parallel 4
ctest --test-dir build-linux-relwithdebinfo -R '^odai_spt_corpus$' --output-on-failure
build-linux-relwithdebinfo/odai_spt_inspector captures/anvil-tes4/audit/profile.json /tmp/aether-spt-corpus.json
```

All three Aether builds regenerated CMake successfully. Remaining limits and
phase boundaries are in [VEGETATION](../VEGETATION.md) and the
[SPT format notes](../formats/spt.md). Seed selection, hierarchy/splines,
leaf/frond UV generation, collision and faithful runtime integration remain open.

## Follow-up: tag 1014 and level-block wire fields

Executed November 28, 2026 after extending the parser. These results supersede
the initial coverage boundary above; the original run remains historical evidence.

- Debug: build passed; 16/16 CTests passed (0.53 s).
- Release: build passed; 16/16 CTests passed (0.49 s).
- ASan/UBSan: build passed; 16/16 CTests passed (2.45 s), with leak detection
  enabled outside the sandbox. No sanitizer diagnostics.
- Focused vegetation tests: 605 assertions in 7 cases passed.
- Legacy inspector rebuilt; synthetic VFS/BSA corpus regression passed (1/1).
- Installed corpus: 113 assets / 750,741 bytes inspected in 45.114 ms (single run,
  same timing scope as above). Zero malformed known-prefix errors; all stop at
  unsupported tag **3000**, so the expected exit code remains 4.

Tag 1014 values were 3 (22 assets), 4 (85), or 5 (6). All matched observed
1016/1017 block counts. The parsed prefixes cover 506,741 source bytes and retain
3,924 opaque spline payloads (66–300 bytes). All began with `BezierSpline ` in
this sample. All 113 provider objects, including content fingerprints, matched
the previous report. The new local report is `/tmp/aether-spt-levels-corpus.json`.

Additional regressions cover every new payload shape's truncated prefixes,
signed integers, count values that must not drive allocations, nonfinite floats,
per-payload and field budgets, byte-exact opaque data including NUL/non-ASCII,
contiguous provenance ranges, JSON's explicit unsupported-semantics flag, and
embedded tag-looking bytes that must not be treated as framing. Existing
load-order/provenance tests remain in the full suite.

This validates wire envelopes only. No tree generator, spline interpreter,
hierarchy validator, rendering or frame-rate claim is introduced.

## Parity increment: leaf/material/LOD prefix and bounded arrays

Executed 2026-11-28. This supersedes the tag-3000 coverage boundary, not the
unsupported geometry-generation status.

- Debug and Release builds passed; 16/16 CTests passed in each (0.35/0.32 s).
- ASan/UBSan build passed; 16/16 tests passed with leak detection (2.59 s).
- Focused vegetation suite: 3291 assertions across 9 cases passed.
- Legacy inspector rebuilt; synthetic VFS/BSA corpus regression passed (1/1).
- Installed winning corpus: 113 assets, 750741 bytes, zero malformed prefixes;
  all stop at unsupported tag 11000, expected exit 4. Single inspection run
  66.138 ms (includes setup; not a renderer/frame-time benchmark).
- Prefixes now cover 631092 bytes, including 407 leaf-map records and 339
  thirteen-component material arrays. All 113 previous field prefixes and
  provider/fingerprint objects compare equal to the prior report.
- Local report: `/tmp/aether-spt-parity-corpus.json`; proprietary source bytes
  used for independent local audit remain outside the repository.

Every newly accepted shape has synthetic truncation tests; real-array components
have nonfinite/offset checks. Counted arrays cover empty/negative/huge counts,
value budgets, exact source envelope sizes, and unknown tails containing plausible
tags. CLI JSON preserves array order and explicitly reports generation unsupported.
The documented 10002–10004 atlas arrays did not occur before the local unsupported
boundary, so their evidence is reference + synthetic only, not a retail atlas
recovery claim. No live renderer, mesh generator or asset cache was changed.


## Wind/collision/frond increment

Executed 2026-11-28:
- Debug and Release builds passed; 16/16 CTests passed (0.34/0.26 s).
- ASan/UBSan build passed; 16/16 CTests passed (2.71 s), including leak
  detection outside the sandbox; no sanitizer diagnostics.
- Focused vegetation suite: 4141 assertions in 10 cases passed.
- Legacy inspector rebuilt; synthetic corpus regression passed (1/1, 0.04 s).
- Installed corpus: 113 assets, 750741 bytes, zero malformed prefixes; all
  stop at 15000 (expected exit 4). Single inspection run 56.618 ms.
- Decoded prefixes total 684251 bytes. All prior fields and provider/fingerprint
  objects compared equal. Nine sphere and nine capsule fields were observed;
  box fields have synthetic/reference coverage only.
- Local report: /tmp/aether-spt-fronds-corpus.json (not committed).

Tests cover every new wire shape, every truncated prefix, finite array components,
array/string/blob budgets, exact ranges, opaque bytes, unchanged input, unknown
tails with plausible tags, and JSON values/unsupported generation. The runtime
renderer and generator are unchanged; no new GPU or frame-rate claim is made.


## Surface/flare/shadow/composite increment: local corpus reaches EOF

Executed 2026-11-28:
- Debug/Release builds and CTests passed: 16/16 each (0.35/0.33 s).
- ASan/UBSan build and CTests passed: 16/16 (2.76 s), leak detection enabled
  outside the sandbox; no sanitizer diagnostics.
- Vegetation: 5230 assertions across 12 cases passed.
- Legacy inspector built; synthetic VFS/BSA corpus regression passed (1/1).
- Installed corpus: 113 assets, 750741 bytes, zero malformed fields and zero
  unsupported tails; exit 0, known-prefix-at-eof. Inspection 62.416 ms, one run
  including setup, not a performance benchmark.
- Prior decoded fields and provider/fingerprint objects compared equal;
  signature plus contiguous field spans cover all 750741 bytes.
- Local report: /tmp/aether-spt-surface-corpus.json (not committed).

All 113 shadow words contain zero, so their integer/float meaning is unresolved.
They are retained as four opaque bytes. Synthetic cases preserve NaN/tag-like
bits without interpreting them and check truncation/budgets. Additional tests
cover every new field's truncated prefixes, nonfinite floats/components, string
encoding/budgets, fixed-array budgets, unaligned fields, unknown tails and JSON
EOF with generation_supported:false. Splines remain opaque. No renderer,
generator or frame-time change is claimed.


## Initial-tree structure increment

Executed 2026-11-28:
- Debug/Release builds and CTests: 16/16 passed (0.31/0.33 s).
- ASan/UBSan build and CTests: 16/16 passed (2.72 s), leak detection enabled
  outside the sandbox, no sanitizer diagnostics.
- Vegetation: 5933 assertions in 15 cases passed.
- Legacy inspector rebuilt; synthetic VFS/BSA corpus test passed (1/1).
- Installed corpus: 113 initial structures validated, 436 level blocks,
  407 leaf-map blocks, 594932 bytes within the validated initial sections.
- All previous decoded fields and provider/fingerprint objects compare equal.
  Wire coverage still reaches EOF in all 113 assets (750741 bytes).
- Local report: /tmp/aether-spt-hierarchy-corpus.json; inspection 71.795 ms,
  single run including setup, not a frame-time benchmark.

Synthetic tests exercise missing/duplicate fields, reordered settings, count
mismatches (including negative and huge declarations), every field-boundary
truncation, unsupported tails on both sides of the scope boundary, empty groups,
source ranges, malformed caller ranges and JSON scope/errors. The first build
caught a test-string quoting error, which was corrected before the successful
builds/tests above. Later-section structure and all generator semantics remain
unsupported. No GPU or visual parity claim is introduced.


## Spline control-point interpretation

Executed 2026-11-28:
- Debug/Release builds and CTests: 16/16 each (0.38/0.33 s).
- ASan/UBSan build and CTests: 16/16 (2.75 s), leak detection enabled outside
  the sandbox, no sanitizer diagnostics.
- Vegetation: 6764 assertions in 19 cases passed.
- Legacy inspector rebuilt; synthetic VFS/BSA corpus test passed (1/1, 0.05 s).
- Installed corpus: all 4037 splines decoded, 8673 control points, no failures.
  All 113 provider/fingerprint, wire-field and tree-structure objects unchanged.
- Report: /tmp/aether-spt-splines-corpus.json, not committed. Final run
  107.686 ms includes inspection/serialization work within the tool's measured
  scope; not a renderer performance result.

Synthetic tests cover every supported spline tag, token/source spans, every
character-prefix truncation, invalid grammar, count/byte budgets, count overflow,
nonfinite/overflow/underflow and malformed numeric tokens at every numeric
position, endpoint/knot order, equal knots, arbitrary tangent/weight preservation,
unsupported trailing data/encoding, caller envelope overflow and JSON success
and diagnostic paths. Tests preserve input bytes. No proprietary fixture or
external implementation was committed.

No spline evaluator or renderer change was made. The evidence validates text
grammar and component roles, not the original runtime's curve sampling or
tangent-weight mapping. Release compilation emitted a GCC vector-copy warning
in an existing vegetation test; all executed tests and sanitizers passed.

## Experimental decoded mesh rendering

Executed 2026-11-28:
- Optimized legacy runtime and preview/import test targets built successfully.
- odai_spt_preview_tests and odai_bethesda_import_tests passed (2/2, 0.06 s).
- Standalone ASan/UBSan build of the preview generator, legacy mesh emitter,
  bounded wire/spline parser and synthetic tests passed with leak detection.
- Aether Debug and sanitizer CTests passed (16/16 each, 0.40/1.77 s).
- Monastery preview captured at 2133x1200 after 90 warmup frames. First capture
  exposed oversized branches; radius/length/bounds were reduced for v2.
- Revised image: /tmp/aether-spt-mesh-preview-v2.png.
- A separate 30-frame GPU capture with VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
  completed with validation=on, no Validation Error/VUID messages in its log
  and no renderer-owned live VkImage handles at shutdown.
  Log: /tmp/aether-spt-mesh-validation.log.

Synthetic tests check 32 seeds, deterministic endpoints, source-level offsets,
64-branch budget, 768 wood/384 leaf triangle budgets, finite/bounded coordinates,
valid indices, no model collision and rejection of truncated source/invalid bounds.
Final revised generator was rerun under ASan/UBSan.

The screenshot visibly remains an exploratory reconstruction: straight branches
and sparse tip foliage, especially on the near right tree. Existing distant
billboards remain. This is evidence of decoded parameters reaching real mesh
rendering, not a visual parity or 60 FPS acceptance result. No stable frame-time
benchmark was performed. The new behavior is opt-in and has an isolated v2 cache.
Screenshots and proprietary inputs are not committed.

## Curved branches and decoded leaf dimensions (preview v5)

Executed 2026-11-28:
- Optimized runtime built; odai_spt_preview_tests and odai_bethesda_import_tests
  passed (2/2, 0.07 s).
- Final generator/emitter/parser synthetic test executable rebuilt with ASan
  and UBSan; passed with detect_leaks=1 outside the sandbox.
- Headless Aether Debug and sanitizer CTests passed (16/16 each, 0.63/2.83 s).
- Final same-camera monastery capture: /tmp/aether-spt-curved-canopy-final.png,
  2133x1200, 90 warmup frames, validation=on. No Validation Error/VUID messages
  in /tmp/aether-spt-curved-canopy-final.log; shutdown reports no live
  renderer-owned VkImage handles.

Tests now verify four-segment wood budgets (3072 triangles maximum), foliage
budget (2304 triangles maximum), deterministic curved paths, source offsets,
finite bounds/indices, profile-driven bow/taper, leaf-size responsiveness,
zero-frequency leaf suppression and malformed input rejection over 32 seeds.
The earlier density experiment produced oversized cards crossing the camera;
v5 uses decoded dimensions with smaller presentation clamps instead.

Visual inspection: branches curve and foliage occupies more of their length,
but the upper trunk of the near tree remains sparse and the crown silhouette
is not faithful. Linear control-polygon sampling, header mappings, leaf scaling
and atlas selection remain experimental. No original spline-evaluation parity
or stable-60-FPS result is claimed. Screenshots remain local, not committed.

## 2026-11-28 upper-canopy visual experiment

Built `odai` successfully in `build-linux-relwithdebinfo` after adjusting the
opt-in preview's length-profile sampling, parent-tangent orientation and child
quota placement. Captured and visually inspected the Weynon view through
`scripts/render-spt-mesh-preview.sh --screenshot /tmp/aether-spt-canopy-v8.ppm 90`.
The local PNG is `/tmp/aether-spt-canopy-v8.png`; proprietary scene captures are
not committed. Upper crowns are fuller, with more branching around the leader.
Some narrow, patchy crowns and conspicuous straight basal limbs remain. Original
SpeedTree evaluation, leaf placement and atlas mapping are still unsupported.
Source provenance and the 64-branch/384-cluster caps remain intact. No frame-rate
benchmark was performed. Tests and sanitizers were explicitly skipped at the
user's request for this visual iteration; earlier results do not validate this
revision.


## 2026-11-28 profile-driven canopy visual experiment

Built `odai` successfully with:
`CCACHE_DIR=/tmp/aether-ccache cmake --build build-linux-relwithdebinfo --target odai --parallel 4`.
Rendered with `scripts/render-spt-mesh-preview.sh --screenshot /tmp/aether-spt-canopy-v9.ppm 90`;
capture completed at 2133x1200, camera (-57900, 13645.5, -87550), yaw 10, pitch 4.
Converted the local capture to `/tmp/aether-spt-canopy-v9.png` and inspected it.
The right-hand crown is broader and less pole-like, with more foliage distributed
along supporting limbs. Coarse leaf clusters, some bare basal limbs and patchy
outer tips remain. Original curve evaluation, atlas assignment and leaf placement
are still unsupported; no parity or frame-rate result is claimed.

Only compilation and a real renderer capture were performed. Tests and sanitizers
were explicitly skipped at the user's request for visual experimentation.
The source data and captures remain local; no proprietary assets are committed.


## 2026-11-28 leaf sprays and terminal canopy coverage

Successfully built `odai` using the optimized build directory and
`CCACHE_DIR=/tmp/aether-ccache`, with `cmake --build build-linux-relwithdebinfo --target odai --parallel 4`.
Rendered and inspected `/tmp/aether-canopy-sky-v11.png` from
`scripts/render-spt-mesh-preview.sh --screenshot /tmp/aether-canopy-sky-v11.ppm 90`.
The 2133x1200 capture uses the same Weynon camera, Clear weather and cinematic
profile as the prior iteration. Cards are separated around supporting twig
frames; the five-level oak now includes its terminal woody level. Coverage is
less regularly clumped, but some sparse tips and conspicuous cards remain.
Atlas mapping and original generator fidelity remain unresolved. Geometry caps
are unchanged; no frame-rate benchmark was performed.

Tests and sanitizers were explicitly skipped at the user's request. The build
and actual screenshots are visual-iteration evidence, not regression acceptance.

## 2026-11-28 Oblivion cloud projection inspection

Inspected the installed base-game Clear WTHR (0x38eee): CNAM references
`Sky\CloudsClear02.dds`, DNAM `Sky\CloudsClear.dds`. Both 1024x1024 textures
were read locally from `Oblivion - Textures - Compressed.bsa` and visually
inspected. Their cloud fields have no fisheye-disc layout. The old application
adapter classified them with Fallout's rotating circular dome projection.
The Oblivion adapter now uses translating planar sheets at layer scales 0.65
and 0.85. These scales/drift rates are presentation choices; original sky mesh
UVs and non-Clear/modded weather appearances have not been verified.

The final capture log reports two authored layers using tiling sheets. Also
rendered and inspected `/tmp/aether-canopy-sky-v11-up.png`, using the same command
with `ODAI_FNV_PITCH=35` and screenshot path `/tmp/aether-canopy-sky-v11-up.ppm`.
Cloud detail is continuous in the inspected overhead view and no longer uses
the rotating radial projection. Fallout's dome path and Skyrim's mesh path
were left separate; their scenes were not retested. No proprietary textures or
captures are committed. Tests and sanitizers were skipped as requested.
