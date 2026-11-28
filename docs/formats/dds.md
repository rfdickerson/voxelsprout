# DDS texture subset

The bounded legacy 2D DDS subset supports RGBA/BGRA 8-bit channels and DXT1/DXT3/DXT5. Assets converts channel data to neutral images or preserves BC payloads, with explicit caller-selected color intent and source provenance.

DX10 headers, cube/array/volume textures and unsupported layouts fail explicitly. No graphics dependency or GPU upload is introduced.

The [asset contract](../ASSETS.md) define exact validation, supported fields, limits and diagnostics.
These pages summarize that contract; they do not expand it.
See [compatibility](../COMPATIBILITY.md) and [sources and licensing](../REFERENCES.md).
Verification uses synthetic fixtures in `tests/aether/fixtures/`, Catch2 suites
in `tests/aether/unit/` and CLI checks in `tests/aether/integration/`.
No external implementations or proprietary fixtures are copied.
