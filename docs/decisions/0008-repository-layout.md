# ADR 0008: Modular layout with preserved legacy sources

Status: Accepted. Date: 2026-11-28.

## Decision

Retain the active `src/aether/` and `tests/aether/` roots during migration. Group
existing implementations by responsibility, use `app/` for CLI composition, and
group tests into `unit/`, `integration/` and `fixtures/`. Move Aether ADRs into
`docs/decisions/` and format contracts into `docs/formats/`.

Keep public include roots and explicit CMake target names stable. Preserve the
separate assets conversion and neutral scene boundaries. Shared archive/plugin
inspection stays shared; directories alone do not justify splitting decoders or
adding abstractions. Introduce future folders only with concrete functionality.

## Rationale and consequences

The older engine already occupies several requested source paths and contains
outstanding local work. Keeping a namespace prevents collisions and accidental
adoption of legacy dependencies. The opt-in legacy build remains available.
This is a source-layout change without parsing or compatibility changes.

CMake explicitly lists relocated files and grants fixture include paths only to
tests. Existing regression suites, sanitizer runs and the scene header isolation
check verify the move. A future removal of the migration namespace requires a
separate reviewed migration after the legacy code's disposition is decided.
See the [repository map](../REPOSITORY.md).
