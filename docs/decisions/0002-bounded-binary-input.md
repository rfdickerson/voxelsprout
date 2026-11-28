# ADR 0002: Borrowed bounded input and structured parse errors

Status: Accepted. Date: 2026-11-27.

## Context

All game files will be untrusted. Host alignment, endian order and C++ object
layout cannot describe on-disk data safely. Parsers need failures with context
without throwing or allocating on each read.

## Decision

Use a non-owning `std::span<const std::byte>` reader with explicit cursor and
`std::expected<T, ParseError>`. Error fields describe offset, count, stride and
available bytes without overflowing to compute a diagnostic. Check offset,
count multiplication and remaining length before access. Failed operations leave
the cursor unchanged; empty end ranges are valid. No raw owning pointers.

Decode integer bytes explicitly in little-endian order; convert signed and
IEEE-754 float bit patterns with `std::bit_cast`. Require eight-bit bytes and
IEEE-754 binary32/binary64 at compile time. Preserve NaN/infinity/negative zero;
semantic constraints belong in later format parsers. All input remains borrowed,
and callers own lifetime/immutability and synchronization of shared cursors.

## Consequences

Core has no graphics or format dependency. Returned spans cannot outlive storage.
The primitive reader does not detect unsupported records or dangling references;
future parsers must add those checks and original-file diagnostic context.
Synthetic tests cover all integer widths, truncated input, endian patterns,
unaligned reads, floating values, cursor behavior, range arithmetic and overflow.

Rejected: packed struct casts, unchecked pointer arithmetic, implicit native
endianness, and exceptions for routine malformed input.
