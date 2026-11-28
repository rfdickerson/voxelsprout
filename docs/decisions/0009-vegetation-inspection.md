# ADR 0009: bounded vegetation inspection before reconstruction

Accepted 2026-11-28.

Legacy SPT has tag-specific payloads and incomplete public documentation.
The existing live tree approximation cannot establish format compatibility.
Start with a bounded known wire prefix, preserve raw metadata and stop at unknown
tags. Keep generation, seed selection and scene integration out of this change.

TREE/REFR decoding extends the existing Aether formats/content path, retaining
source ownership, load order and unknown fields. JSON reporting is an application
concern, not part of the parser. There is no graphics dependency.

For corpus inspection, the legacy build exposes `aether_spt_wire` from the same
core/SPT source files and links it only into `odai_spt_inspector`, alongside the
existing legacy VFS. This narrowly relaxes the previous prohibition on mixing
build graphs for a **headless tool only**. Aether libraries still never depend on
legacy code; no renderer or runtime links to this bridge. The target requires
C++23, even though the surrounding legacy build defaults to C++20.

This avoids duplicating archive extraction or importing the entire legacy engine
into Aether. The report explicitly distinguishes known-prefix inspection from
geometry support. Future parsing increments require evidence and malformed-input
fixtures; future rendering changes require separate visual and timing validation.
