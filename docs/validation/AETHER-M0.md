# Aether Milestone 0 verification

Executed locally on 2026-11-27: Linux x86-64, GCC 16.2.1, CMake 4.3.0,
Ninja 1.13.2. These are local results, not remote CI results.

## Results

| Check | Result |
| --- | --- |
| Debug configure and complete build | Passed |
| Debug CTest | 6/6 passed |
| Release configure and complete build | Passed |
| Release CTest | 6/6 passed |
| ASan + UBSan configure and complete build | Passed |
| ASan + UBSan CTest, leak detection enabled | 6/6 passed outside tracing sandbox |
| Catch2 core suite | 26 test cases, 12,047 assertions passed |
| Independent `aether_core`, tests/fetch disabled | Configured and built successfully |
| Compile command inspection | All three project translation units use C++23; sanitizer build contains ASan/UBSan and fail-fast flags; no Vulkan include dependency |
| Sanitizer executable linkage | `libasan` and `libubsan` present; no Vulkan library |
| Whitespace/diff review | `git diff --check` passed; new source/build/docs reviewed |
| Windows / remote GitHub Actions | Not executed; jobs configured |
| Legacy ODAI tests / real game data / GPU | Not run; outside this milestone |

CTest registers one Catch2 suite plus five CLI checks (help, version, no arguments,
invalid arguments and extra arguments). CLI tests check exact exit status and
expected output, so unexpected sanitizer exits cannot satisfy a negative test.
The core suite covers all integer widths and truncations, signed boundaries,
unaligned input, little-endian floats, special float encodings, empty data,
seeking, cursor preservation, borrowed ranges, size overflow, exhaustive small
range combinations and independent reader cursors. Fixtures are hand-authored
byte arrays with no game content.

## Reproduction and local accommodations

The sandbox could not resolve the Catch2 download host. The pinned 3.8.1 archive
was downloaded with network access and its SHA-256 verified against the value
recorded in `cmake/Aether.cmake`, then extracted under ignored
`build-aether-deps/Catch2-3.8.1`. Local configurations used the documented offline
source override; the CMake network-fetch path itself was not executed locally.

The initial configure selected the host's ccache compiler wrapper, which tried
to write outside the sandbox. A fresh configure using `/usr/bin/g++` succeeded.
The following commands were executed for each of `aether-debug`, `aether-release`
and `aether-sanitize` (with `--fresh` on the corrected Debug configure):

```sh
cmake --preset aether-debug -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DFETCHCONTENT_SOURCE_DIR_CATCH2="$PWD/build-aether-deps/Catch2-3.8.1"
cmake --build --preset aether-debug -j 4
ctest --preset aether-debug
```

After the final test refinements, all three builds were rebuilt. Debug and Release
CTest passed again. The initial sanitizer CTest ran assertions successfully but
LeakSanitizer failed because the sandbox uses tracing; this was not recorded as a
pass. The final `ctest --preset aether-sanitize` ran outside that restriction and
passed with the preset unchanged:

```text
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
```

Independent core verification:

```sh
cmake -S . -B build-aether-core -G Ninja -DBUILD_TESTING=OFF \
  -DAETHER_FETCH_CATCH2=OFF -DCMAKE_CXX_COMPILER=/usr/bin/g++
cmake --build build-aether-core --target aether_core -j 2
```

The final Catch2 count was obtained by executing
`./build-aether-debug/aether_core_tests --reporter compact`.

## Assumptions and unresolved questions

- Preserve existing uncommitted ODAI work; Aether is a separate default build,
  not a destructive repository reset. Decide legacy removal in a later milestone.
- Retain the existing MIT license and copyright notice. Catch2 is explicitly
  approved as a test-only BSL-1.0 dependency; no external parser code was copied.
- Skyrim 2011 is the planning baseline; decide edition, patch and DLC profiles
  for all three games before M1 compatibility claims.
- Choose the first playable game's acceptance slice before M6.
- Windows execution evidence, Clang validation and remote CI results remain open.
- UESP format-page retrieval was blocked; verify its contents and licensing before
  relying on it. Aether currently implements no Bethesda format semantics.
