# ARCH-009: Retire unused composite UI panels

Status: Implemented
Priority: P2
Rank: 9

## Current structure and evidence

The UI target still compiles five composite panels without callers in the searched
repository source or tests. On 2026-10-03 their headers and implementations totalled:

| Panel | Lines (.h + .cc) |
| --- | ---: |
| GridPickerPanel | 266 |
| SelectionInspectorPanel | 356 |
| ResourceBarPanel | 177 |
| FactionPanel | 324 |
| EventTrackerPanel | 155 |
| Total | 1,278 |

- [CMakeLists.txt](../../../CMakeLists.txt) lists all five in `odai_ui`.
- [grid_picker_panel.h](../../../src/ui/widgets/grid_picker_panel.h) describes
  building/zone selection; [selection_inspector_panel.h](../../../src/ui/widgets/selection_inspector_panel.h)
  exposes tile yields, city actions and placement previews.
- Class-name and include-path searches across `src`, `tests`, scripts, CMake and
  documentation found definitions, self-includes and build entries; the only
  additional class reference was a comment in `dialogue_panel.h`.
- `nav.py owner src/ui/widgets/grid_picker_panel.cc` reports `odai_ui`;
  `nav.py tests src/ui/widgets/grid_picker_panel.h` returns no associations.
  Neither result alone proves a widget is unused.

## Problem and development impact

These panels expand the apparent supported UI surface and compilation work despite
having no identified Bethesda consumer. Their strategy-game examples invite agents
to extend retired concepts. Human and AI developers must repeatedly establish which
widgets are actually used before making UI changes.

## Proposed direction and deletion scope

Revalidate references, then delete the five header/implementation pairs and their
CMake entries. Remove the stale FactionPanel comment. Preserve shared primitives,
dialogue, journal, minimap, input and other retained RPG UI behavior. Do not remove
widget dependencies merely because these panels use them; establish their remaining
callers separately. No replacement abstraction is needed.

Expected reduction: approximately 1,278 source lines plus build entries/comments;
this is an audit count, not a required quota. No supported external widget API was
established: verify that assumption against packaging and documented consumers.

## Dependencies, blast radius and risk

Independent of ARCH-002–008. Scope is `src/ui/widgets`, its CMake source list and
stale references. Read `src/ui/AGENTS.md` and `tests/AGENTS.md` before implementation.
Low runtime risk if caller checks hold; any newly discovered supported consumer
must be migrated or the corresponding panel retained with a documented reason.

## Validation and acceptance criteria

- [x] Repeat class/include searches across tracked code, tests, build/install rules
  and documented integrations; record the removal or retention decision per panel.
- [x] Delete unused implementations rather than replacing them with wrappers.
- [x] Build `odai_ui` and `odai`; run `odai_ui_tests` and `odai_swf_font_tests`.
- [x] Run imported-scene Vulkan smoke to retain renderer/UI integration coverage.
- [x] Regenerate navigation maps after reconfiguration; deleted paths disappear.
- [x] Report net source reduction and verify retained RPG UI tests are unchanged
  in intent. Do not weaken coverage to obtain a deletion count.

## Implementation and verification (2026-10-03)

Removed GridPickerPanel, SelectionInspectorPanel, ResourceBarPanel, FactionPanel
and EventTrackerPanel: each had only definitions, self-includes and CMake entries
in the repeated tracked-repository class/include search. The sole additional
reference was the FactionPanel comparison in dialogue_panel.h, now removed.
Packaging installs executables, resources and documentation, with no public UI
header/library export; no documented external consumer was found. Shared widget
dependencies remain, and no test sources or assertions were changed.

The ten deleted files remove 1,278 lines; the dialogue comment removes one net
source line, for 1,279 net C++ source/header lines removed (plus three net CMake
lines). No replacement wrappers were introduced.

Verification passed:

- `cmake --preset linux-vcpkg` and build of `odai_ui`, `odai`,
  `odai_ui_tests`, `odai_swf_font_tests`, `odai_imported_scene_vulkan_smoke`.
- Exact CTest selection for `odai_ui_tests` and `odai_swf_font_tests`: 2/2.
- Imported-scene Vulkan smoke: exit 0 with the installed LunarG SDK library
  path and `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`; local evidence:
  `/tmp/arch-009-vulkan-smoke.log`. No validation errors were reported.
- Navigation maps regenerated after configuration; all ten deleted paths are
  absent. `python3 tools/ai/validate.py`: 8/8 checks passed.
- Final scoped diff review and `git diff --check` passed.

Generated maps also reflect the pre-existing checkout's Bethesda include changes.
Product parity status is unchanged because this is an architecture ticket.
