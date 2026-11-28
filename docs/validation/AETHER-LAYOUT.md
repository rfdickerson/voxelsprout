# Aether layout reorganization verification

Executed locally on Linux, 2026-11-28, with GCC 16.2.1, CMake 4.3.0 and Ninja
1.13.2. Existing build trees used the local Catch2 3.8.1 source override at
`build-aether-deps/Catch2-3.8.1`; no dependency change or download was needed.

## Builds and tests

Executed configure, build (`--parallel 4`) and CTest for each of the
`aether-debug`, `aether-release` and `aether-sanitize` presets. All configured and
compiled successfully; each passed all 14 registered tests, including Catch2
unit suites and synthetic CLI integration tests. No sanitizer errors were
reported. The sanitizer test preset enabled ASan/UBSan and leak detection
(`detect_leaks=1:halt_on_error=1`); CTest ran outside the tracing sandbox so
LeakSanitizer could operate. No test was skipped or disabled.

Also executed:

```sh
cmake -S . -B build-aether-core -G Ninja -DBUILD_TESTING=OFF -DAETHER_FETCH_CATCH2=OFF
cmake --build build-aether-core --target aether_core aether_formats aether_content aether_assets --parallel 4
```

All four libraries built successfully without test or graphics dependencies.
The scene header compile check passed in all three configurations; its compile
command contained only the scene public include directory, with no core,
formats, assets or fixture include directories.

## Preservation and layout checks

A pre-edit SHA-256 snapshot of 715 legacy files under source, tests, tools,
scripts, CMake and workflows matched after the move. All 28 relocated C++,
fixture-header and CMake-test files matched their original bytes. Public APIs
and target names were retained; the NIF public header's documentation path was
updated. Existing local legacy changes were preserved.

No empty directories were found in the active source/test, format-documentation
or ADR trees. Active documentation links resolve. Obsolete moved source paths,
`docs/adr/` and `docs/NIF.md` references were removed from active build inputs
and documentation. `git diff --check` passed.

## Limits

This was a layout change; no new format support or game compatibility is claimed.
Windows CI and the opt-in legacy build were not executed locally. The migration
namespace remains until a separately reviewed legacy disposition permits moving
Aether into occupied top-level source paths. See the [repository map](../REPOSITORY.md).
