# ARCH-013: Consolidate shader build rules and track real dependencies

Status: Proposed
Priority: P1
Rank: 13

## Current structure and evidence

[CMakeLists.txt](../../../CMakeLists.txt) defines nearly identical
`add_slang_shader` and `add_slang_variant` command bodies. Both depend on the source
plus one manually curated `SLANG_SHARED_INCLUDES` list. Three policy headers are
added through separate `APPEND DEPENDS` rules. No compiler depfile is wired in.

[imported_static.frag.slang](../../../src/render/shaders/imported_static.frag.slang)
imports `pbr` and `light_clusters`. `light_cluster_cull.comp.slang` and
`contact_shadow_trace.comp.slang` also import `light_clusters`. Neither
`pbr.slang` nor `light_clusters.slang` appears in the shared dependency list or
other CMake dependency declarations inspected on 2026-10-03.

## Problem and development impact

The declared build graph does not track these module edits. Incremental shader
validation can therefore use stale SPIR-V, while edits to any listed shared module
invalidate every shader. Agents must remember both language imports and a second
manual dependency list; normal/variant commands can drift independently.

This audit establishes missing declared edges, not an observed rendered failure.
Reproduce the incremental-build behavior before implementing the fix.

## Proposed direction and deletion scope

Use one shader command helper accepting an optional output name and definitions.
Preserve all current output names, stages, variant defines and installation paths.
Have the supported Slang compiler emit dependency information consumed by CMake,
if supported by the repository's compiler/generator versions. Verify that mechanism
locally before choosing it; otherwise use a bounded explicit dependency solution
with regression coverage for transitive imports and policy headers.

Once complete, delete the duplicated helper body and superseded global/manual
dependency plumbing. This is a build-ownership change, not shader algorithm work,
a generalized render graph or a new shader preprocessing framework.

## Dependencies, blast radius and risk

Independent of ARCH-004/007. Read `src/render/AGENTS.md`; changes belong to shader
CMake rules and focused incremental-build verification. Runtime behavior should
remain identical, but missing variants or incorrectly escaped dependency paths can
break clean builds or packaging. No reliable net-line estimate before choosing the
compiler-supported mechanism; report actual reduction rather than adding wrappers.

## Validation and acceptance criteria

- [ ] In an isolated build, demonstrate the current missed rebuild when only
  `pbr.slang` or `light_clusters.slang` changes, then verify it is fixed.
- [ ] Edits to direct/transitive modules and shared C++ policy headers rebuild all
  affected normal and variant outputs; unrelated modules avoid global rebuilds.
- [ ] A no-op rebuild compiles no shaders. Test dependency paths containing spaces.
- [ ] Clean and incremental shader builds preserve output inventory, stages/defines
  and package paths; no stale pre-existing SPIR-V is required for success.
- [ ] Run imported render policy, PBR material and imported-scene Vulkan smoke tests;
  run existing package verification for installed shader artifacts.
- [ ] Review supported generator/compiler behavior and document any bounded fallback.
- [ ] Record removed duplicate CMake lines and incremental commands before/after.
