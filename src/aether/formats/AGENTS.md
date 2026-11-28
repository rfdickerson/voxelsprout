# Versioned binary inspection

- Own archive/plugin framing and diagnostic offsets; do not resolve content or
  implement game behavior here. No Vulkan, filesystem I/O or decompression.
- Public include root is formats/include; dependency is aether_core only.
- Read docs/INSPECTION.md for accepted profiles, evidence and deliberate limits.
- Archive success means header/index extents, not validated entries or payloads.
- Plugin inspection success means uncompressed framing, not record semantics or loadability.
- index_plugin shares that validation path. read_plugin_metadata adds M2 wire
  fields only; identity normalization and master lookup remain in content.
- Validate with aether.inspection and aether.inspection.cli in Debug, Release and
  ASan/UBSan presets. Include malformed synthetic inputs for every new rule.

- DDS parsing validates the bounded texture subset in docs/ASSETS.md; run aether.assets
  and aether.assets.cli tests too. Conversion/channel changes belong in assets.

- NIF mesh parsing is the exact subset in docs/formats/nif.md; do not skip unknown blocks.
  Run aether.assets.nif and aether.assets.nif.cli alongside existing suites.
