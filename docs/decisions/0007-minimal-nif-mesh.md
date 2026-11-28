# ADR 0007: A bounded root-shape NIF conversion

Status: Accepted. Date: 2026-11-28.

## Decision

Implement the documented Morrowind 4.0.0.2 two-block root-shape subset before
introducing a scene graph or per-game material system. Formats validates all
supported fields/references and returns owned wire values. Assets converts those
values to a concrete neutral Mesh and a separate source-provenance sidecar.
Only identity transforms are accepted; positions, attributes and winding are
preserved. No generated normals, coordinate changes or default materials.

## Rationale and consequences

The bounded shape/data graph has no recursive traversal or guessed unknown-block
skipping. Both source block orders are supported with explicit reference checks.
Unsupported semantics fail rather than being discarded. The scene target gains
only the concrete mesh value used by this converter, with no format dependency.
No external code or libraries are adopted.

Most retail meshes, node hierarchies, materials and later game NIF versions remain
unsupported. This is geometry conversion evidence, not full M3 completion or game
compatibility. Broader support requires dedicated tests and documented semantics;
it must not be enabled merely by relaxing the version or block-count checks.
