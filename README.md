# Project Aether

An independent C++23 open-world RPG engine intended to support user-provided
Morrowind, Oblivion (2006), and Skyrim data with a modern Vulkan 1.4 renderer.
**Milestones 0–2 provide CPU foundations, bounded binary inspection and content resolution.
No game is playable in Aether.**

## Build and test

Use CMake 3.24+, Ninja, and a C++23 compiler/standard library with `std::expected`
(for example GCC 13+ or recent Visual Studio 2022). No Vulkan, Slang, window
system, game data, or vcpkg installation is required for this milestone.

```sh
cmake --preset aether-debug
cmake --build --preset aether-debug --parallel 4
ctest --preset aether-debug
./build-aether-debug/aether --help
```

Repeat with `aether-release` for optimized tests and `aether-sanitize` for combined
ASan/UBSan on GCC/Clang with installed runtimes. Sanitizer failures stop tests;
Linux enables leak detection. MSVC does not support this combined preset.
On Windows, use an x64 Visual Studio developer shell with Ninja on PATH and
run `build-aether-debug\aether.exe --help`.

Tests use Catch2 3.8.1 (BSL-1.0), located as an exact installed package or fetched
from a SHA-256-verified archive. The first test-enabled configure needs network
access unless the dependency is installed or supplied locally. Offline:

```sh
cmake --preset aether-debug -DFETCHCONTENT_SOURCE_DIR_CATCH2=/absolute/path/to/Catch2-3.8.1
```

To require an installed package, set `-DAETHER_FETCH_CATCH2=OFF` and use
`CMAKE_PREFIX_PATH` as needed. The production core has no third-party dependency:

```sh
cmake -S . -B build-aether-core -G Ninja -DBUILD_TESTING=OFF -DAETHER_FETCH_CATCH2=OFF
cmake --build build-aether-core --target aether_core
```

## Inspect archives and plugins

```sh
./build-aether-debug/aether inspect archive --profile morrowind /path/to/file.bsa
./build-aether-debug/aether inspect plugin --profile oblivion /path/to/file.esp
./build-aether-debug/aether inspect plugin --profile skyrim-classic /path/to/file.esp
```

Profiles are explicit; Skyrim means the original PC line, not SE/AE.
Archive success covers header/index extents only. Plugin success covers
uncompressed framing and HEDR, with other contents opaque. This does not establish
loadability. Compressed records and extended sizes are rejected; inputs are
limited to 256 MiB. See [inspection scope and diagnostics](docs/INSPECTION.md).

## Resolve a load order

```sh
./build-aether-debug/aether resolve --profile morrowind Base.esm Patch.esp
./build-aether-debug/aether resolve --profile oblivion Base.esm Patch.esp
./build-aether-debug/aether resolve --profile skyrim-classic Base.esm Patch.esp
```

Files stay in the supplied order. Master validation, stable identities, full
revision history, deletion tombstones and selected reference diagnostics are
available through `aether_content` and the CLI. The result owns source bytes and
preserves offsets and master declaration order. Missing references make the CLI
fail explicitly. TES3 identity coverage is currently STAT/SPEL/NPC_/SCPT/RACE/CLAS/FACT/BODY; reference
checks cover NPC_/RACE NPCS, NPC_ SCRI/RNAM/CNAM/ANAM/BNAM/KNAM, FACT ANAM, BODY FNAM and later-generation REFR.NAME. See the
[content resolution contract](docs/CONTENT.md) for the supported subset and limits.

## Design and status

- [Vision](docs/VISION.md)
- [Architecture and dependency graph](docs/ARCHITECTURE.md)
- [Milestone roadmap](docs/ROADMAP.md)
- [Compatibility matrix](docs/COMPATIBILITY.md)
- [Sources and licensing decisions](docs/REFERENCES.md)
- [Architectural decisions](docs/decisions/0001-foundation-and-migration.md)
- [Foundation verification](docs/validation/AETHER-M0.md)
- [Inspection verification](docs/validation/AETHER-M1.md)
- [Content verification](docs/validation/AETHER-M2.md)

Aether uses the existing repository's MIT license. Catch2 retains its own license;
see [notices](THIRD_PARTY_NOTICES.md). No proprietary game assets are included in
the Aether foundation. Aether is not affiliated with Bethesda or OpenMW.

## Existing checkout migration

This is an incremental foundation inside an existing ODAI checkout. Its old
sources, local changes, vcpkg manifest, and legacy documentation remain preserved;
they are not linked into Aether or evidence of Aether compatibility. New code lives
under `src/aether/`, with tests under `tests/aether/`. Future game semantics belong
under `src/games/` in separate targets when implemented.

The default plain CMake configure selects Aether. Existing legacy presets
(including `default` and `linux-vcpkg`) explicitly select `AETHER_BUILD_LEGACY=ON`;
use the `aether-*` presets above for new work. Legacy CI is manual only; Aether CI
runs Linux Debug/Release/ASan+UBSan and Windows Debug/Release. Legacy source
removal and asset-history review require a separate migration milestone.


Milestone 3 begins with headless DDS texture conversion into neutral, owned image
values. For example: `aether convert texture --profile morrowind --color-space srgb texture.dds`.
The command converts in memory and reports mip/provenance information. See
[ASSETS](docs/ASSETS.md) for accepted formats and limits. Broader NIF/material conversion
remains pending; M3 is partial.

A minimal Morrowind mesh path is also available:
`aether convert mesh --profile morrowind triangle.nif`. Only the documented
[NIF 4.0.0.2 root-shape subset](docs/formats/nif.md) is accepted; materials, hierarchies,
non-identity transforms and later game versions fail explicitly.

See the [Aether repository map](docs/REPOSITORY.md) for the current modular layout,
[format contracts](docs/formats/README.md), and [layout verification](docs/validation/AETHER-LAYOUT.md).
