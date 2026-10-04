# ARCH-012: Detect stale navigation evidence after include and configuration edits

Status: Proposed
Priority: P1
Rank: 12

## Current structure and evidence

[tools/ai/nav.py](../../../tools/ai/nav.py) stores `schema_version`, build path,
configuration and a hash of root `CMakeLists.txt` in generated provenance.
Query startup compares the build path/root CMake hash and agreement between maps.
It does not compare the recorded include graph with current include directives or
the recorded configuration with a newly configured File API reply at the same path.
Generation checks the root CMake file's timestamp, not all project CMake inputs.

Thus an include-only edit can leave `includers`, `reaches`, scoped `find` closure
and test associations stale without the existing guard rejecting the maps. A
same-directory reconfiguration can likewise leave internally consistent but obsolete
maps. These are control-flow findings; no working source was modified to reproduce
them during this audit.

## Problem and development impact

Agents use these queries to choose both context and tests. Stale evidence can hide
a new dependency or omit focused validation even when the query exits successfully.
Manual instructions to regenerate require users to recognize exactly the changes
the tool is supposed to help them understand.

## Proposed direction

Track provenance for the actual configured inputs and include graph. Prefer CMake
File API evidence for configuration inputs; do not build another CMake parser.
Detect changed include directives, deleted inputs and reconfiguration at query time,
or refresh the affected graph with a clearly stated result. Distinguish harmless
function-body edits from dependency changes where practical so normal development
does not require needless regeneration. Keep outputs bounded and deterministic.

## Dependencies, blast radius and risk

Independent of engine refactors; supports ARCH-011. Scope is `tools/ai`, its tests,
map schema/provenance and instructions. Read `tools/ai/AGENTS.md` first. No engine
source deletion is claimed. Avoid hashing/traversing assets, captures, vendor trees
or whole build directories; inspect only configured project inputs and relevant
source/include evidence. Do not mistake improved freshness for runtime coverage.

## Validation and acceptance criteria

- [ ] In isolated fixtures, add/remove an include and delete an included file;
  affected queries reject stale evidence or return a correctly refreshed graph.
- [ ] Reconfigure the same build path with different target options/configuration;
  old maps are detected even when root `CMakeLists.txt` is unchanged.
- [ ] Change an included project CMake file and demonstrate configure/regenerate
  guidance rather than accepting obsolete configuration evidence.
- [ ] Verify documented behavior for body-only changes and measure query overhead.
- [ ] Mixed map generations fail clearly; schema upgrades have an actionable error.
- [ ] Generate twice and compare deterministic output; run existing navigation
  validation and focused tests in full/headless configurations as applicable.
