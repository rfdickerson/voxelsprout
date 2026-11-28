# Aether M3 texture-slice verification — 2026-11-28

## Unit tests and builds

Executed the existing Linux GCC/Ninja configurations:

```sh
cmake --build --preset aether-debug --parallel 4
ctest --preset aether-debug
cmake --build --preset aether-release --parallel 4
ctest --preset aether-release
```

Both runs passed **12/12 CTest targets**, including all M0–M2 regressions.
`aether_texture_tests --reporter compact` passed **5574 assertions in 7 cases**.
The asset CLI test executes 25 positive/negative commands across three profiles.
All compiler logs contain no warnings/errors. No dependencies were added.

Synthetic tests cover all five accepted encodings, exact channel/alpha and BC
payload preservation, multiple/partial/non-square mip layouts, source/output
ranges, owned lifetimes, explicit color intent, malformed/unsupported layouts,
limits and overflow, every truncated fixture prefix and header-byte mutations.
A separate scene-only translation unit compiles without formats/core include paths.

## Sanitizers

```sh
cmake --build --preset aether-sanitize --parallel 4
ctest --preset aether-sanitize
```

**12/12 passed** with ASan, UBSan and leak detection enabled. Tests ran in the
approved untraced host context because LeakSanitizer cannot run under the sandbox
tracer. No sanitizer findings; no sanitizer was disabled.

## Independent libraries

```sh
cmake -S . -B build-aether-core -G Ninja -DBUILD_TESTING=OFF \
  -DAETHER_FETCH_CATCH2=OFF -DCMAKE_CXX_COMPILER=/usr/bin/g++
cmake --build build-aether-core --target aether_core aether_formats aether_content aether_assets -j 4
```

Configure and library builds passed without tests, Catch2 or graphics dependencies.
The scene target is header-only and is consumed by assets. CI definitions include
the asset library and new CTest cases. No remote CI or Windows execution is claimed.

## Scope, decisions and remaining work

M3 remains **Partial**. [ADR 0006](../decisions/0006-neutral-texture-conversion.md) records
the concrete scene/image boundary, provenance sidecar and explicit interpretation.
[ASSETS](../ASSETS.md) defines accepted formats and limits. CLI conversion creates
an owned in-memory image and reports it; no cooked output format is invented.
All profile coverage is synthetic standalone-container evidence.

NIF parsing/mesh conversion, material semantics, content-linked asset lookup,
scene assembly and GPU upload remain unimplemented. More texture layouts also
remain unsupported. Original-engine/retail verification and decisions on the
first NIF/material subset are still needed. No proprietary data, external code or
copied fixture was used. Existing unrelated checkout changes were left intact.


## Continuation: minimal Morrowind NIF mesh slice — 2026-11-28

Implemented the exact subset in [NIF](../formats/nif.md), with format parsing separated
from neutral mesh conversion and owned provenance. Positions, normals, UVs and
triangle order remain unchanged; indices widen to uint32. Both shape/data block
orders are tested. Unsupported semantics return errors, including properties,
skins, controllers, transforms, hierarchies and later game versions.

Executed `cmake --build --preset` followed by `ctest --preset` for aether-debug,
aether-release and aether-sanitize: **14/14 CTest targets passed in each**.
Sanitizers retained ASan/UBSan and leak detection in the approved untraced context.
NIF Catch2 passed **3938 assertions in 6 test cases**; the new NIF CLI suite has
**11 checks**. Tests cover exact geometry/provenance, input lifetime, both block
orders, optional arrays, all truncated prefixes, invalid references/counts/indices,
non-finite floats, resource limits, unsupported features and byte mutations.

Final compiler logs have no warnings/errors. An initial test comparison warning
was corrected to use a float literal before final verification. Independent
core/formats/content/assets targets rebuilt with BUILD_TESTING off and no graphics.
The scene-header compilation also includes Mesh and has no format/core include
root. Diff whitespace and new documentation link checks passed.

M3 remains partial. This slice does not establish retail compatibility, material
semantics, automatic asset discovery, broader scene conversion or GPU behavior.
Windows and remote CI were not executed. No external code, schemas or proprietary
fixtures were imported; sources/licenses are recorded in NIF and REFERENCES.
