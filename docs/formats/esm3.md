# TES3 plugins — Morrowind

The morrowind profile accepts TES3 framing and HEDR 1.2/1.3. Content resolution uses typed record identities, with selected NAME-based records and SCHD script identities. References and override chains retain source offsets and load order.

Plugin framing is shared in formats/common/inspection.cpp; wire metadata is in formats/esm/plugin_metadata.cpp. This is not full record or script support.

The [inspection contract](../INSPECTION.md) and [content contract](../CONTENT.md) define exact validation, supported fields, limits and diagnostics.
These pages summarize that contract; they do not expand it.
See [compatibility](../COMPATIBILITY.md) and [sources and licensing](../REFERENCES.md).
Verification uses synthetic fixtures in `tests/aether/fixtures/`, Catch2 suites
in `tests/aether/unit/` and CLI checks in `tests/aether/integration/`.
No external implementations or proprietary fixtures are copied.
