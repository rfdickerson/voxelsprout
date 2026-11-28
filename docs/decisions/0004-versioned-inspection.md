# ADR 0004: Explicit profiles and bounded envelope inspection

Status: Accepted. Date: 2026-11-27.

## Context

M1 needs useful binary inspection for three generations without introducing
content resolution, game semantics, asset decoding, or new third-party code.
Headers overlap between games; format versions do not establish product origin
or executable patch level. Retail input is untrusted and may be very large.

## Decision

Add `aether_formats`, depending only on core. Its public API borrows spans and
returns value summaries or structured errors with absolute source offsets.
Keep file I/O and presentation in the CLI. Require an explicit kind/profile;
select PC profiles and future patch/expansion baselines in INSPECTION.md.

Inspect BSA headers and index extents, with success explicitly labeled as partial
validation. Inspect complete uncompressed plugin framing and HEDR versions;
reject compressed records and extended lengths rather than pretend to decode
them. Unknown semantic payloads remain opaque, reported as such. Preserve raw
input and declared metadata; do not resolve or normalize identities/load order.
Use game-specific version/flag policies even when framing code is shared.

Bound CLI reads at 256 MiB, parser work at one million objects, and nesting at
64 levels using iterative traversal. Larger/unsupported inputs fail explicitly.
The CLI always prints scope limitations on success. No archive paths are extracted
and no file content is executed. Future full validation/extraction needs its own
acceptance criteria, reference checks and tests.

## Consequences

M1 is useful for inspecting metadata and diagnosing malformed envelopes but
cannot certify archive integrity, plugin semantics, or loadability. Large retail
archives, compressed plugin records and XXXX fields may be rejected. Supporting
those encodings later must preserve the current diagnostic and scope contracts.
Selected patch/expansion baselines are targets, not actual retail test evidence.

All fixtures are authored synthetic bytes. Reference projects retain their own
licenses; no external code/schema was copied and no new dependency was adopted.
Debug/Release/sanitizer tests and headless library compilation gate completion.
