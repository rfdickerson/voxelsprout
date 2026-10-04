# ARCH-011: Enforce architectural include boundaries

Status: Proposed
Priority: P1
Rank: 11

## Current structure and evidence

- `odai_source_includes` in [CMakeLists.txt](../../../CMakeLists.txt) exposes the
  entire `src` root to targets; linker dependencies do not restrict header access.
- [character_builder.h](../../../src/import/bethesda/character_builder.h) includes
  `render/renderer_types.h` although importer → renderer is the wrong conceptual
  direction. ARCH-005 owns removing that specific coupling.
- [tools/ai/validate.py](../../../tools/ai/validate.py) checks configured target
  cycles, ownership exceptions and selected portable link dependencies, but has no
  general rule for forbidden local include edges.
- [.github/workflows/ci.yml](../../../.github/workflows/ci.yml) builds/tests/packages
  the engine without running an include-boundary check.

## Problem and development impact

An accidental upward dependency can compile successfully and become part of the
next agent's assumed architecture. Prose guides describe intended boundaries but
cannot prevent private backend headers or presentation contracts spreading into
runtime/importer code. Reviewers must reconstruct those rules on every change.

## Proposed direction

Add a small checked layer policy to existing navigation tooling, consuming configured
source ownership and local include evidence. Enforce foundational/focused-library,
importer, runtime and presentation boundaries and limit Vulkan backend headers to
their owner plus explicitly named tests. Handle header-only contracts explicitly;
do not infer ownership solely from their directory or absence of a compile target.

Baseline known violations as exact edges with reasons and owning tickets. Reject
new violations; retire exceptions as ARCH-005/006 land. Report the source, include,
actual owner and allowed direction. Integrate this check into CI using freshly
configured metadata. Avoid a new general dependency framework or a second build
description; a small boundary policy is sufficient.

## Dependencies, blast radius and risk

ARCH-005 removes an existing violation; ARCH-006 clarifies integration ownership.
Neither blocks introducing a checked baseline. ARCH-012 improves evidence freshness;
until then CI must generate immediately before checking. Scope is tooling, focused
tooling tests, CI and local guidance; production interfaces need not change here.
No source-line reduction is promised; the gain is a durable, locally checkable rule.

Textual includes do not resolve all preprocessor/configuration cases. Test angle
includes of project headers, quoted includes and path normalization; clearly report
what remains outside the check. Keep full/headless configurations distinct and do
not scan vendor or reference sources.

## Validation and acceptance criteria

- [ ] Synthetic cases demonstrate an allowed edge, forbidden upward edge, backend
  leak, header-only contract and documented integration/test exception.
- [ ] A new forbidden include fails with actionable ownership evidence; stale or
  overbroad exceptions cannot silently hide unrelated edges.
- [ ] Full and headless CI runs generate and check their own configured evidence.
- [ ] Current known violations are linked to remediation tickets, not silently
  accepted by directory-wide exclusions.
- [ ] Existing navigation queries and validation continue to pass.
- [ ] Demonstrate that a representative agent can identify and validate a boundary
  violation from the diagnostic and local guide without reading the repository map.
