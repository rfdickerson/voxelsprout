# Aether Milestone 1 verification

Executed 2026-11-27 on Linux x86-64, GCC 16.2.1, CMake 4.3.0 and Ninja 1.13.2.
The existing M0 offline Catch2 source and direct compiler configurations were
reused. No original game files or external fixtures were read or added.

## Executed checks

| Check | Result |
| --- | --- |
| Debug build and CTest | Passed, 8/8 entries |
| Release build and CTest | Passed, 8/8 entries |
| ASan + UBSan build and CTest with leak detection | Passed, 8/8 entries |
| New inspection Catch2 suite | 15 cases, 4,150 assertions passed |
| Existing core suite | Passed as part of all three CTest configurations |
| Inspector CLI integration | 20 invocations passed: valid archive/plugin and corrupt/unsupported/empty input for each game; invalid kind/profile/arguments and file I/O errors |
| Independent core and formats, tests/fetch disabled | Both static libraries built |
| Compiler diagnostics | No warnings/errors in final M1 Debug/Release/sanitizer build logs |
| Windows, remote CI, retail data, graphics, legacy engine | Not executed; no claims made |

Commands executed:

```sh
cmake --build --preset aether-debug -j 4
ctest --preset aether-debug
cmake --build --preset aether-release -j 4
ctest --preset aether-release
cmake --build --preset aether-sanitize -j 4
ctest --preset aether-sanitize
./build-aether-debug/aether_inspection_tests --reporter compact
cmake -S . -B build-aether-core -G Ninja -DBUILD_TESTING=OFF \
  -DAETHER_FETCH_CATCH2=OFF -DCMAKE_CXX_COMPILER=/usr/bin/g++
cmake --build build-aether-core --target aether_core aether_formats -j 4
```

Builds automatically reran CMake configuration for the new targets. Sanitizer
CTest ran outside the tracing sandbox, as required for LeakSanitizer on this
host, with unchanged preset settings:
`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1` and
`UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`. No sanitizer checks were disabled.

## Coverage and review

All three profiles have positive archive and plugin fixtures, all required
truncation prefixes, wrong versions, corrupt sizes and counts, and oversized
integer fields. Tests cover HEDR absence/duplication/size/version, nested parent
bounds, absolute diagnostic offsets, archive count agreement and index overlap,
zero/absent-name envelopes, explicit profile mismatches, compressed/extended
encoding rejection, TES3 save rejection, and object/depth limits. Deterministic
mutations of every fixture byte exercise bounds and diagnostics under sanitizers.

Regression coverage prevents reusing Skyrim archive flag meanings in Oblivion
and prevents interpreting a TES3 flag as later-generation compression. The archive
suite deliberately accepts data truncated after the index extents because that
is the advertised scope, not full archive integrity validation. Unknown plugin
payloads remain opaque; advisory counts are reported without correction.

CLI fixtures are independently authored byte vectors, written only to ignored
build directories, and include paths with spaces. Successful output reports its
limited scope; failed parses return code 4 with source byte offsets. CLI wrappers
check exact exit codes so sanitizer failures cannot satisfy expected rejection.
Build definitions expose only each library's own headers and link formats to core;
no graphics dependency or legacy source is introduced.

## Remaining limitations

See [INSPECTION](../INSPECTION.md) for the selected PC patch/expansion targets and
accepted versions. Those baselines have no retail verification yet. Archive entry
and payload validation, extraction, decompression, compressed plugin records,
XXXX subrecords, semantic references/load order, and actual product detection
remain unsupported. Regular-file input above 256 MiB is rejected. The API is
written with checked size arithmetic, but 32-bit execution has not been tested.
Windows and remote GitHub CI remain unexecuted. No game playability is claimed.
