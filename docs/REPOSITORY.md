# Aether repository map

The active implementation stays under `src/aether/` while the older engine and
its outstanding local changes remain in place. This follows the proposed modular
layout without colliding with legacy `src/core/`, `src/games/` or renderer code.
Only directories with concrete implementation or documentation are created.

```text
cmake/Aether.cmake                 explicit targets and tests
src/aether/
  AGENTS.md
  core/io/                        bounded binary reading
  core/include/aether/core/       public core API
  formats/common/                 versioned archive/plugin inspection
  formats/esm/                    plugin wire metadata for the three profiles
  formats/dds/                    DDS decoding
  formats/nif/                    bounded NIF decoding
  formats/include/aether/formats/ public format API
  content/load_order/             identity, provenance, overrides and references
  content/include/aether/content/ public resolution API
  assets/textures/                DDS-to-neutral-image conversion
  assets/meshes/                  NIF-to-neutral-mesh conversion
  assets/include/aether/assets/   conversion API and provenance sidecars
  scene/include/aether/scene/     neutral owned image and mesh values
  app/                           headless CLI composition and file I/O
  (subsystem AGENTS.md files remain at their subsystem roots)
tests/aether/
  AGENTS.md
  unit/                          Catch2 suites and scene header isolation check
  integration/                   CLI CMake test scripts
  fixtures/                      synthetic builders and fixture writers
docs/
  decisions/                     architectural decision records
  formats/                       per-format scope and evidence entry points
  validation/AETHER-*.md          executed verification records
.github/workflows/aether.yml      Linux and Windows build/test matrix
```

Public include paths and target names are stable. Each target exposes only its
own headers. Fixtures are private test dependencies. `assets` owns conversion
and provenance; `scene` is independent of formats, core, content and graphics.
The future renderer consumes neutral scene values, never Bethesda wire types.

Shared envelope inspection remains in `formats/common`, with game-specific
version dispatch. Shared plugin metadata stays in `formats/esm`; separate
`esm3/esm4/esm5` source directories would currently split coupled functions or
create placeholders. The per-generation contracts are documented separately.
No empty renderer, runtime, shader, game, cache, tool or test directories have
been added. Create those only alongside working milestone functionality. Future
game semantics still belong in `src/games/` in distinct Aether targets, as required
by the project instructions; existing legacy implementations are not adopted.

The root CMake entry point and presets preserve the opt-in legacy build through
`AETHER_BUILD_LEGACY=ON`. Existing legacy assets, scripts, tools and documentation
remain in place. This reorganization adds no capabilities or dependencies and
does not advance the [roadmap](ROADMAP.md). See [architecture](ARCHITECTURE.md),
[ADR 0008](decisions/0008-repository-layout.md) and
[verification](validation/AETHER-LAYOUT.md).
