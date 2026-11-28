# ADR 0003: C++23, Ninja, Catch2 and CPU sanitizers

Status: Accepted. Date: 2026-11-27.

## Context

The engine needs headless tests independent of graphics on Linux and a portable
Windows build. `std::expected` requires compiler and library support, not merely
a language flag. Release tests must not disappear under NDEBUG.

## Decision

Use CMake 3.24+, Ninja, target-scoped C++23 requirements and a configure-time
`std::expected` check. Provide Debug, Release, and combined ASan/UBSan presets.
Instrument project core, executable and tests with both sanitizers and propagate
runtime linkage to core consumers. Reject unsupported sanitizer compilers rather
than quietly disabling instrumentation. MSVC Debug/Release is the Windows CI path.
The fetched Catch2 framework itself is not instrumented; Aether test/production
translation units are. Leak detection is enabled on the Linux sanitizer path.

Adopt Catch2 3.8.1 under BSL-1.0 explicitly as a test-only dependency. Use an exact
installed package or SHA-256-pinned archive; allow offline source provision.
Do not vendor external implementations. Retain upstream license notices when
redistributing its source. `BUILD_TESTING=OFF` removes all test dependencies.
Register one Catch2 executable and CLI behavior tests with CTest; all test cases
are still selected by the Catch2 runner. No configure-time test discovery runs
an instrumented executable.

## Consequences

Tests require a network connection on first configure unless supplied locally.
Production builds need no dependencies beyond the C++ toolchain. CI defines
Linux Debug/Release/sanitizers and Windows Debug/Release; only actual run evidence
justifies claiming those passed. Future graphics tests will be separate from
headless parser and content verification.

The MIT repository license is retained. OpenMW, xEdit and NifTools remain
reference sources only; their implementations are not adopted. See REFERENCES.
