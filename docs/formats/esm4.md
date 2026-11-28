# TES4 plugins — Oblivion (2006)

The oblivion profile uses 20-byte record/group headers and HEDR 0.8/1.0. Stable identities combine the originating plugin with the low 24-bit FormID; the file-local master index is resolved against the declared master list.

Compressed records and extended-size subrecords are unsupported. Selected reference checks do not imply game semantics or full record support.

The [inspection contract](../INSPECTION.md) and [content contract](../CONTENT.md) define exact validation, supported fields, limits and diagnostics.
These pages summarize that contract; they do not expand it.
See [compatibility](../COMPATIBILITY.md) and [sources and licensing](../REFERENCES.md).
Verification uses synthetic fixtures in `tests/aether/fixtures/`, Catch2 suites
in `tests/aether/unit/` and CLI checks in `tests/aether/integration/`.
No external implementations or proprietary fixtures are copied.
