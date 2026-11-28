# BSA archive envelopes

Selected profiles accept Morrowind magic/version 0x100, Oblivion BSA 103 and classic Skyrim BSA 104. Inspection checks bounded headers and minimum index extents.

Filename tables, entries, payload extraction and decompression are not implemented. Success does not establish that an archive can be loaded. Shared code is in formats/common/inspection.cpp.

The [inspection contract](../INSPECTION.md) define exact validation, supported fields, limits and diagnostics.
These pages summarize that contract; they do not expand it.
See [compatibility](../COMPATIBILITY.md) and [sources and licensing](../REFERENCES.md).
Verification uses synthetic fixtures in `tests/aether/fixtures/`, Catch2 suites
in `tests/aether/unit/` and CLI checks in `tests/aether/integration/`.
No external implementations or proprietary fixtures are copied.
