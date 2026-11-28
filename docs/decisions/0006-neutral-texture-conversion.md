# ADR 0006: Neutral texture values and explicit interpretation

Status: Accepted. Date: 2026-11-28.

## Context

M3 needs a first useful asset conversion without coupling the future Vulkan
renderer to Bethesda containers. DDS pixels can be validated independently of
NIF and materials, but legacy headers do not settle color-space or game shader
meaning. Unsupported layouts must not produce replacement textures.

## Decision

Implement bounded legacy 2D DDS parsing in formats and conversion in a new
`aether_assets` target. Introduce a header-only `aether_scene` target containing
only the concrete Image/ImageMip/encoding/color-space values used by this converter.
Formats depends on core; assets depends on formats and scene; scene uses only
standard C++. No placeholder mesh, material, renderer or scene-system classes.

Convert BGRA to RGBA and preserve supported BC block bytes. Own all output mips
and payload data, retaining original ranges and source labels in a separate
provenance sidecar. Require explicit color-space intent. Reject unsupported
encodings/topologies instead of substituting behavior. CLI conversion is in-memory;
no speculative cooked serialization is introduced.

## Consequences

Neutral images can be consumed independently of format parsing. Memory includes
one payload copy, and color-space correctness remains the caller's responsibility
until material interpretation exists. All three profiles share this container
subset without claiming identical material semantics. No external code or new
library dependency is adopted. Headless tests and sanitizer checks cover parsing,
conversion, provenance and unsupported cases. M3 remains partial: NIF, materials
and integration with resolved content require separately tested implementation.
