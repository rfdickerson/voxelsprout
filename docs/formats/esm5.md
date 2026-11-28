# TES4 plugins — classic Skyrim

The skyrim-classic profile uses 24-byte record/group headers, HEDR 0.94/1.70 and form versions at most 43. Stable identities retain origin plugin, master mapping and revision provenance.

TES4 magic does not uniquely identify Skyrim. SE/AE/VR are outside scope. Compressed records and extended-size subrecords are unsupported; semantics are not assumed equivalent to Oblivion.

The [inspection contract](../INSPECTION.md) and [content contract](../CONTENT.md) define exact validation, supported fields, limits and diagnostics.
These pages summarize that contract; they do not expand it.
See [compatibility](../COMPATIBILITY.md) and [sources and licensing](../REFERENCES.md).
Verification uses synthetic fixtures in `tests/aether/fixtures/`, Catch2 suites
in `tests/aether/unit/` and CLI checks in `tests/aether/integration/`.
No external implementations or proprietary fixtures are copied.
