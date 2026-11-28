# Content resolution

- Own master dependency validation, stable record identities, revision history,
  deletion tombstones and explicitly selected reference checks.
- Read docs/CONTENT.md before extending identity/reference support.
- Parsing/framing remains in aether_formats; content has no filesystem or Vulkan
  dependency. Game mechanics belong in src/games/.
- Preserve source bytes, spelling, master declaration order, and absolute offsets.
- Do not silently reorder supplied files or guess unsupported TES3 keys.
- Validate aether.content and aether.content.cli plus the existing suites in
  Debug, Release and ASan/UBSan configurations.
