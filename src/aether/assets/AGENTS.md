# Asset conversion

Convert validated format data into neutral scene values. Keep filesystem access
in tools and format assumptions in formats. Preserve source offsets in provenance
sidecars; scene headers must not expose format or Vulkan types. Read docs/ASSETS.md.
Run asset unit/CLI tests plus existing suites in Debug, Release and ASan/UBSan.

For mesh conversion also read docs/formats/nif.md. Preserve source coordinates and winding;
unsupported materials/transforms must fail rather than receive defaults.
