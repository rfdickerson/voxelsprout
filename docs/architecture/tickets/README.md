# Architecture improvement backlog

These tickets capture the architecture improvement audit of the working checkout.
Each ticket records its implementation status; product capability status is separate.
Rank reflects expected development/validation payoff, scope and risk. No P0 issue
was established by the bounded audit. Tickets are engineering improvements rather
than product capability definitions, so they do not add entries to PARITY.md.

| Rank | Ticket | Priority | Direction | Status |
| --- | --- | --- | --- | --- |
| 1 | [ARCH-001](ARCH-001-portable-validation.md) | P1 | Decouple portable validation from presentation builds | Implemented |
| 2 | [ARCH-002](ARCH-002-application-transitions.md) | P1 | Extract testable application transition orchestration | Proposed |
| 3 | [ARCH-003](ARCH-003-session-contracts.md) | P1 | Narrow session mutation and presentation callback contracts | Proposed |
| 4 | [ARCH-004](ARCH-004-explicit-configuration.md) | P1 | Resolve renderer configuration explicitly and report effective values | Proposed |
| 5 | [ARCH-005](ARCH-005-geometry-contracts.md) | P2 | Separate shared geometry contracts from renderer interfaces | Proposed |
| 6 | [ARCH-006](ARCH-006-integration-ownership.md) | P2 | Give streaming and navigation integration explicit build ownership | Proposed |
| 7 | [ARCH-007](ARCH-007-vulkan-resource-locality.md) | P2 | Localize Vulkan effect resource state and lifecycle | Proposed |
| 8 | [ARCH-008](ARCH-008-probe-command-locality.md) | P2 | Partition Bethesda probe commands and publish dispatch metadata | Proposed |
| 9 | [ARCH-009](ARCH-009-retire-unused-ui-panels.md) | P2 | Delete unused composite UI panels | Implemented |
| 10 | [ARCH-010](ARCH-010-retire-compatibility-scaffolding.md) | P3 | Retire unused include/package compatibility scaffolding | Implemented |
| 11 | [ARCH-011](ARCH-011-enforce-include-boundaries.md) | P1 | Enforce include boundaries with focused CI diagnostics | Proposed |
| 12 | [ARCH-012](ARCH-012-navigation-evidence-freshness.md) | P1 | Detect stale include/configuration navigation evidence | Proposed |
| 13 | [ARCH-013](ARCH-013-shader-build-dependencies.md) | P1 | Consolidate shader commands and fix incremental dependency tracking | Proposed |

## Follow-up audit: 2026-10-03

ARCH-009–013 extend the existing backlog without duplicating ARCH-002–008.
Ranks 1–8 retain the original audit ordering; appended ranks identify this follow-up
batch, not a claim that a P1 build correctness issue should wait behind P3 cleanup.
For the new batch, address ARCH-013 and ARCH-012 first for trustworthy validation,
then ARCH-011 for boundary enforcement. ARCH-009 is an independent deletion slice;
ARCH-010 has lower payoff and requires a source-compatibility decision.

The bounded review used current CMake declarations, navigation queries, local
ownership guides and targeted source/reference searches. It identified 1,278 lines
in five apparently unused composite UI panels and 176 lines in 44 old-path forwarding
headers as candidates, not approved deletions or guaranteed savings. Tickets state
the revalidation and compatibility checks required before removal. Source/build
files, existing gameplay work and product capability statuses were not changed.
No engine builds or runtime tests were run for this documentation-only audit.

Do not delete `src/world/spatial_index.h`: the Vulkan backend still includes it.
Do not infer that `oblivion_nif_lab` is disposable from its absence in CMake: the
active NIF decoder cites its investigation tooling. Internal newvegas names,
ODAI_FNV environment variables, Vulkan GI voxel shaders, and Bethesda puzzle logic
are not obsolete merely because their names resemble retired features.

## Working a ticket

Read the owning local AGENTS.md, revalidate the cited evidence in the current
checkout, and choose the smallest coherent slice. Evidence counts/file sizes are
audit snapshots, not acceptance thresholds. Use the navigation tools to identify
owners, direct dependencies and focused tests; regenerate maps after build/include
changes. Record the tests and before/after locality or dependency measurements
before marking a ticket complete. If a slice also implements a product capability,
follow that capability's Definition of Done and the root status policy separately.

ARCH-001 improves verification for subsequent runtime work. ARCH-003 and ARCH-004
can make later ARCH-002 slices easier to isolate, but are not prerequisites for a
bounded door-transition extraction. ARCH-005 can support ARCH-006; neither requires
a whole-repository include restructuring. ARCH-007 must retain explicit renderer
control flow. ARCH-008 preserves static executable dispatch.

## Audit limits and findings not promoted to tickets

The audit used configured CMake/CTest metadata, include relationships and targeted
source windows; it did not crawl every source body. The configured target graph
had no cycles. Header/runtime/disabled-configuration cycles are not ruled out.

High fan-in for math, logging and basic widget contracts did not establish harmful
ownership. Large parsers were not flagged by size alone. Jolt's call_once-guarded
global initialization did not demonstrate a lifecycle failure. No pervasive service
locator, problematic inheritance hierarchy, generated/source mixing or confirmed
duplicated domain logic was established. Headless UI state verification and pixel
verification serve different purposes; that distinction alone is not a defect.

For the current-state inventory and navigation experiments, see
[agent-navigation.md](../agent-navigation.md).
