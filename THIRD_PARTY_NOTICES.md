# Third-party notices

## Aether Milestone 0

Aether foundation source uses the repository MIT license. Production core and CLI
use only the C++ standard library. Tests use Catch2 3.8.1 under the Boost Software
License 1.0: https://github.com/catchorg/Catch2/blob/v3.8.1/LICENSE.txt . Catch2 is
fetched with an archive hash or supplied by the builder; it is not vendored or
linked into production targets. Preserve its license and copyright notices when
redistributing source. See docs/REFERENCES.md and ADR 0003 for the explicit adoption
decision. No external engine/parser implementation was copied for this milestone.

## Preserved legacy ODAI dependencies

ODAI source is MIT licensed; see LICENSE. Dependencies retain their own licenses.
The vcpkg manifest and baseline identify the dependency set. Installed packages
include vcpkg port copyright/license texts under `share/doc/odai/dependencies`.
Inter fonts include their SIL Open Font License in `assets/fonts/LICENSE-Inter.txt`.

Direct dependencies include GLFW, Dear ImGui, Jolt Physics, miniaudio,
nlohmann/json, stb, Vulkan headers/loader, Vulkan Memory Allocator and zlib.
Slang is a build tool used to compile the engine’s own shaders. Optional XeSS
requires a separately supplied SDK; it is not included in the Linux package.

The host supplies glibc, the Vulkan loader and GPU drivers. Review the staged
package’s resolved shared libraries and associated notices before publishing.
No Bethesda or mod-author assets are licensed by ODAI’s MIT license or included
in the binary package. See docs/ASSET_PROVENANCE.md for unresolved source-history
items; a dependency inventory is not a completed provenance review.
