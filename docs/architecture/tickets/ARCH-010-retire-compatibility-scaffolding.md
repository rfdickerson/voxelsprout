# ARCH-010: Retire unused compatibility scaffolding

Status: Implemented
Priority: P3
Rank: 10

## Current structure and evidence

The 2026-10-03 audit found 44 tracked forwarding headers, totalling 176 lines, in
`src/import/fnv` and `src/games/newvegas`. For example,
[asset_source.h](../../../src/import/fnv/asset_source.h) forwards to the Bethesda
header and adds a namespace alias through `legacy_names.h`.

Scoped searches found no includes of those old directory paths in active source,
tests, scripts or build declarations. All forwarding destinations checked exist;
these are compatibility shims, not broken headers.

[cmake/odai_ui-config.cmake.in](../../../cmake/odai_ui-config.cmake.in) also remains,
referencing `ODAI_UI_HAS_VULKAN`, `odai_ui_vulkan` and an exported targets file.
The inspected CMake entrypoint and `cmake/` files contain no consumer of this
template or `install(EXPORT ...)`/package-config generation. Current
[Packaging.cmake](../../../cmake/Packaging.cmake) installs executables/resources.

## Problem and development impact

Multiple apparent include entrypoints complicate searches and ownership decisions.
The orphan package template suggests a supported SDK path that the current build
does not generate. Agents can mistake either for an active extension boundary.

## Proposed direction and deletion scope

Start by removing the unreferenced UI package template after checking all tracked
build entrypoints. Audit the old include paths as a separate compatibility slice:
remove only paths with no supported source-compatibility obligation. If compatibility
is intentionally retained, document canonical entrypoints and the reason for the
small shim set instead of multiplying adapters.

Keep internal `newvegas` class names and `ODAI_FNV_*` environment variables as required
by root policy. Namespace aliases and the additional forwarding headers under the
canonical Bethesda directory require separate caller checks; they are not included
in the 176-line deletion estimate. Do not perform a cosmetic global rename.

## Dependencies, blast radius and risk

Independent of other tickets. Read the importer/application local guides first.
Potential changes are compatibility headers, the unused template and stale docs.
Repository evidence cannot establish absence of external consumers. Retiring source
include compatibility has higher risk than deleting the unused template, and must
have an explicit supported-consumer/deprecation decision in the implementation PR.

## Validation and acceptance criteria

- [x] Record tracked references and the compatibility decision for each retired
  path family; preserve any documented supported use or supply its migration.
- [x] Remove the orphan template only after checking all configure/install paths.
- [x] Build full presentation and headless configurations, including tools/tests.
- [x] Run importer, actor movement and traversal tests for removed shims; run the
  existing package verification for packaging changes.
- [x] Confirm preserved class names/environment variables and game-data formats.
- [x] Regenerate maps if their include closure changes; report actual deleted lines
  and remaining justified shims. No requirement to delete all 44 headers.

## Implementation and verification (2026-10-03)

Compatibility decision: retire the 33 `src/import/fnv/*.h` and 11
`src/games/newvegas/*.h` forwarding headers. Tracked-path searches found only
root navigation guidance outside the shims and this ticket, with no source,
test, script, configure, install or documented integration consumer. Packaging
exports executables/resources, not a supported C++ SDK. Repository searches cannot
exclude private external consumers; retirement intentionally breaks those old
include paths. Migration is documented in CONTRIBUTING.md, including the two
renamed destination headers. No wrapper replacement was added.

Retain the three canonical runtime forwarding headers
`games/bethesda/newvegas_{app,actors,collision}.h`, whose comments explicitly offer
downstream source compatibility. Retain both canonical `legacy_names.h` headers
as opt-in namespace migration entrypoints. These five bounded compatibility
headers have no internal consumer; their purpose and canonical alternatives are
now documented. No global rename, class/environment changes or serialization
changes were made.

All tracked CMake entrypoints/templates, presets and install declarations were
searched before deleting `cmake/odai_ui-config.cmake.in`; no consumer, package-config
generation or target export was found. Actual deletion: 176 forwarding-header
lines plus 17 template lines = 193 lines across 45 files.

Passed verification:

- Full `linux-vcpkg` and `linux-vcpkg-headless` configure/build with tools and
  BUILD_TESTING enabled; logs `/tmp/arch-010-{presentation,headless}-build.log`.
- Importer/format, residency, actor movement and traversal focused CTest selection:
  presentation 16/16; headless 15/15 (actor movement is presentation-only).
  Logs `/tmp/arch-010-{presentation,headless}-tests.log`.
- Navigation maps regenerated; configured include closure unchanged by deleting
  unreferenced headers. Navigation validation: 8/8. Diff whitespace check passed.
- Retained class names, environment variables and game-data format implementations
  untouched by this ticket; existing tests/assertions were not modified.

Packaging acceptance completed after restoring `packaging/odai.desktop` and
`SECURITY.md`. The desktop entry launches the installed setup UI with
`odai-launcher` and passes `desktop-file-validate`. Package verification now
requires both restored inputs. Existing install rules remain intact.

- `cmake --install build-linux --prefix /tmp/arch-010-package`: passed.
- `python3 scripts/verify_package.py /tmp/arch-010-package`: passed, 57 valid
  shaders, no proprietary-format assets, installed version/help checks passed.
- Package verification with `--smoke build-linux/odai_imported_scene_vulkan_smoke`
  and LunarG validation enabled: exit 0, no validation errors. Evidence:
  `/tmp/arch-010-package-verify.log`. The verifier removes its temporary smoke
  executable after running it; the test executable is not shipped.
- `odai_launcher_tests`: 1/1 passed; final `git diff --check` passed.

All acceptance criteria are satisfied. Product PARITY.md is unchanged because
this is an architecture ticket.
