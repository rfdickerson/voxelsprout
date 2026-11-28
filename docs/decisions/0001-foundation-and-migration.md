# ADR 0001: Isolated foundation and explicit dependency direction

Status: Accepted for Milestone 0. Date: 2026-11-27.

## Context

The checkout already contains a large ODAI implementation and unrelated local
changes. Aether needs a minimal independent foundation without destroying that
work or claiming its game support. The assignment forbids placeholder classes.

## Decision

Make plain root CMake configure select Aether. Keep the existing CMake body intact
behind `AETHER_BUILD_LEGACY=ON`; existing legacy presets explicitly select it.
Place new implementation under `src/aether/`, tests under `tests/aether/`, and
active build definitions in `cmake/Aether.cmake`. Preserve legacy code and changes.
Make old CI manually triggered and add automatic Aether CPU-only CI.

Implement only core, CLI and tests. Document separate future parsing, resolution,
game semantics, runtime, conversion and rendering layers. Do not create empty
libraries or interfaces. Export only each target's own public include directory.
Future game mechanics go under `src/games/`. Dependency arrows are acyclic;
renderer never depends on Bethesda formats, and parsing never depends on Vulkan.

## Consequences

Aether builds without the old vcpkg or GPU stack. Legacy files remain visible and
must be clearly distinguished in documentation. A later cleanup decision is
required; this is not a pristine rewritten repository. Legacy behavior is not
revalidated by M0 and no automatic migration of capabilities is claimed.

Rejected: deleting the old tree, silently adopting old support claims, or linking
the existing engine wholesale. All would obscure the new compatibility boundary.
