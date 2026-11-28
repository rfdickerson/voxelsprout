# Aether architecture

## Implemented foundation, inspection and resolution

`aether_core` is a C++23 static library with a narrow public include root at
`src/aether/core/include`. It contains `BinaryReader`, `ParseError`, and
`ParseResult<T>` (`std::expected`). The `aether` executable implements help,
version, explicit profile-based headless archive/plugin inspection, and content
resolution.
`aether_formats` depends only on core and exports its own public include root.
Its original header/framing inspection functions remain allocation-free; SPT, indexed inspection and wire
metadata extraction allocate bounded value objects. `aether_content` consumes
that metadata to validate master order, map stable identities and retain source
bytes plus full revision chains. The CLI owns filesystem access. See the
[content contract](CONTENT.md) and [ADR 0005](decisions/0005-content-resolution.md). See
[the inspection contract](INSPECTION.md) and [ADR 0004](decisions/0004-versioned-inspection.md). `aether_core_tests`
links the core and Catch2. No target exposes all of `src/` as an include path.

```mermaid
flowchart LR
  CLI[aether CLI] --> Assets[aether_assets]
  Assets --> Formats
  Assets --> Scene[aether_scene]
  CLI --> Content[aether_content]
  Content --> Formats[aether_formats]
  CLI --> Formats
  ContentTests[aether_content_tests] --> Content
  ContentTests --> Catch
  Formats --> Core[aether_core]
  InspectionTests[aether_inspection_tests] --> Formats
  InspectionTests --> Catch
  Tests[aether_core_tests] --> Core
  Tests --> Catch[Catch2 test dependency]
```

The active implementation is isolated under `src/aether/` because this checkout
contains an older engine with outstanding changes. `AETHER_BUILD_LEGACY=ON`
selects that preserved build instead. The bounded SPT decoder bridge serves the headless corpus tool and the opt-in
legacy mesh preview described in [ADR 0010](decisions/0010-experimental-spt-mesh-preview.md);
Aether libraries have no legacy dependencies.
See [ADR 0001](decisions/0001-foundation-and-migration.md). Existing `docs/architecture/`,
`docs/capabilities/`, and `docs/PARITY.md` describe the legacy engine. Aether's
status is in [COMPATIBILITY](COMPATIBILITY.md) and [ROADMAP](ROADMAP.md).

The first M3 slice adds `aether_assets` (DDS-to-image conversion) and the
header-only `aether_scene` (concrete neutral image and mesh values). The minimal NIF mesh path uses the same boundaries ([NIF](formats/nif.md)). Assets depends on
formats and scene; scene has no format/core/graphics dependency. Conversion
provenance is a sidecar, not part of the renderer-facing image. See
[ASSETS](ASSETS.md) and [ADR 0006](decisions/0006-neutral-texture-conversion.md).

## Intended subsystem graph

Arrows mean compile/link dependencies. Names below are planned responsibilities,
not empty targets or classes. Introduce each target only with its first tested
implementation. Each target exports its own public headers, lists sources
explicitly, and uses PRIVATE dependencies unless its public API needs them.

```mermaid
flowchart TD
  App[Application composition] --> Games[Game-specific semantics]
  App --> Adapter[Scene conversion]
  App --> Renderer[Renderer]
  Games --> Content[Content resolution]
  Games --> Runtime[Runtime systems]
  Content --> Formats[Binary formats]
  Adapter --> Content
  Adapter --> Scene[Neutral render scene data]
  Renderer --> Scene
  Renderer --> Vulkan[Vulkan 1.4]
  Runtime --> Core[Core]
  Formats --> Core
  Scene --> Core
```

| Subsystem | Owns | Must not own or depend on |
| --- | --- | --- |
| Core | Bounded reads, structured errors; later only proven common primitives | Game formats, simulation, Vulkan |
| Binary formats | Validated on-disk structures, version dispatch, raw unknown payloads | Load-order policy, game mechanics, graphics |
| Content resolution | Master dependencies, record identity, provenance, override chains, asset lookup | Vulkan, simulation behavior |
| Game semantics (`src/games/`) | Separate Morrowind, Oblivion and Skyrim rules, record interpretation and script meaning | GPU resource management |
| Runtime | World state lifecycle, scheduling, later concrete shared simulation services | Bethesda record layouts, game-specific rules, renderer internals |
| Scene conversion | Translate supported resolved content to neutral mesh/material/scene values; diagnose unsupported conversion | Vulkan handles, frame execution |
| Renderer | GPU ownership, synchronization, shader compilation integration, frame execution | Bethesda formats, plugin load order, game rules |
| Application | Select game profile, compose services, pass scene snapshots and input | Reimplement format parsing or game rules |

Runtime executes game decisions through explicit calls and data. Shared services
do not call back into game libraries through a dependency cycle. Introduce a
contract only when a concrete feature requires it; prefer value objects and
composition. Content owns source provenance even when scene conversion creates
render-ready data. Renderer-facing values must contain no NIF or ESM types.

## Supporting three generations

Use distinct format/version decoders and distinct game profiles. Shared record
signatures do not justify shared semantics. Preserve source file identity, local
record identity, source byte offset, master mapping, and complete override history
before creating runtime entities. Runtime entity IDs must remain separate from
on-disk record identifiers. TES3 identity and later-generation FormID resolution
require separate evidence and test cases; do not normalize away differences.

Content resolution establishes deterministic order and reference mapping; game
libraries interpret that resolved data. A shared archive or numeric helper is
acceptable only when tests establish the common contract. Record families,
material variants, scripts, and save compatibility are enabled per named game
profile, never inferred merely from a matching field name.

Unknown versions or required semantics must be reported with source context and
an explicit unsupported status. A future inspection tool may preserve opaque
bytes; runtime execution must reject unsupported required behavior. No fallback
material or script no-op may masquerade as compatible behavior. See the
[compatibility matrix](COMPATIBILITY.md).

## Binary reader contract

The reader borrows `std::span<const std::byte>`; the owner keeps storage alive and
immutable while it is read. Returned slices borrow the same storage. Readers
have independent cursors; concurrent use of a single mutable cursor needs caller
synchronization. Reads allocate no memory and throw no parsing exceptions.

`region(offset, count, element_size)` validates the offset first, checks count
multiplication with division, and then checks length against remaining capacity.
No unchecked offset-plus-length addition or reinterpretation of file structs is
used. Empty ranges at the end are valid, including zero-size elements; offsets
past the end are invalid even for empty ranges. Offsets are relative to the
reader's span. Future nested format parsers must attach original-file context.

`read_le<T>` supports signed and unsigned 1/2/4/8-byte integers except bool.
It assembles little-endian bytes and bit-casts signed representations.
`read_f32_le`/`read_f64_le` bit-cast decoded integer bits into IEEE-754 values.
Compile-time assertions reject unsupported byte/float representations. NaNs,
infinities and negative zero are preserved; whether a field permits them is a
format/game validation decision. No alignment assumption is made.

Failure returns code, offset, count, element size and available bytes; failed
reads and seeks leave the cursor unchanged. The reader only checks byte access;
it cannot validate future record references, version support or semantic values.
Those validations belong in format/content layers and require their own tests.

## Build and verification policy

CMake 3.24+, Ninja, C++23 with `std::expected`. No platform-specific code is needed
for the foundation. Debug, Release and ASan+UBSan use separate build directories.
CMake verifies language-library support and sanitizer linkage. Catch2 is test-only
and pinned to 3.8.1 with archive integrity verification. `BUILD_TESTING=OFF`
removes all Catch2 discovery/downloads. See [ADR 0003](decisions/0003-build-and-tests.md).

CI builds Linux Debug/Release/sanitizers and Windows MSVC Debug/Release. Catch2
checks remain active under NDEBUG. Headless-library CI confirms no test or graphics
SDK dependency. Future dependency changes require target-level review and a
corresponding CI build; merely having separate folders does not enforce layering.
The renderer milestone will define required/optional device capabilities before
Vulkan initialization and use explicit synchronization and resource lifetimes.

## Repository organization

See the [repository map](REPOSITORY.md) for concrete source and test locations and
[ADR 0008](decisions/0008-repository-layout.md) for the legacy-preserving layout.
The assets conversion and neutral scene boundaries remain separate targets.

## Vegetation inspection

The bounded [SPT prefix](formats/spt.md) and Oblivion TREE/REFR wire metadata
extend formats/content without adding geometry generation or graphics. See
[vegetation scope and remaining questions](VEGETATION.md).


The formats-only initial SPT structure pass consumes wire inspection values and
returns ranges into their unchanged field array. It validates a documented
prefix without introducing game-level procedural roles, renderer dependencies or
a runtime bridge. The CLI reports its status separately from wire coverage.


Spline text interpretation remains in formats, with typed control-point values
and absolute numeric-token spans alongside unchanged wire fields. It neither
evaluates game-specific parameter curves nor introduces a runtime dependency.
The existing headless inspector bridge compiles the same independent decoder.


The optional legacy mesh preview privately consumes the decoder at the importer
boundary. Renderer-facing geometry remains format-neutral. See ADR 0010 for the
explicit approximation policies, bounded geometry, cache and collision isolation.
