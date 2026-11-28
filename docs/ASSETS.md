# Milestone 3: asset conversion (partial)

The first implemented slice converts standalone legacy DDS textures into owned,
neutral image values. A minimal Morrowind NIF mesh slice is now documented in
[NIF](formats/nif.md). Material interpretation, asset lookup through
archives/load order, scene assembly and GPU upload remain unimplemented. M3 is
**Partial**; a successful texture conversion is not game or material compatibility.

## CLI

```sh
./build-aether-debug/aether convert texture --profile morrowind --color-space srgb texture.dds
./build-aether-debug/aether convert texture --profile oblivion --color-space linear texture.dds
./build-aether-debug/aether convert texture --profile skyrim-classic --color-space srgb texture.dds
```

The command performs the actual conversion in memory and reports encoding, mip
sizes/pitches, source offsets and provenance. It does not write a cooked file.
Exit 0 means the bounded conversion succeeded; 2 invalid arguments; 3 I/O failure;
4 format, unsupported-feature or resource failure. The separate `convert mesh`
command accepts the NIF subset; material conversion commands are not accepted. No unsupported material is assigned a default representation.

All three existing profiles accept the same documented standalone DDS subset.
This is shared container support verified synthetically, not evidence that every
texture/material used by those games is supported. Profiles and source labels
are caller assertions, not file-derived edition or patch detection.

## Accepted texture subset

- Legacy 128-byte DDS container, one 2D surface and a contiguous mip chain.
- 32-bit RGBA or BGRA with explicit 8-bit R/G/B/A masks and RGB+alpha flags.
  BGRA converts to RGBA by swapping red/blue bytes, preserving alpha exactly.
- DXT1/DXT3/DXT5 map to neutral BC1/BC2/BC3. All block bytes are retained exactly;
  this conversion removes the container and describes the image, not decompression.
- Partial mip chains are accepted. A zero mip count means one level; positive
  counts cannot exceed the chain down to 1x1. Dimensions halve with a minimum of
  one. BC tails occupy whole blocks. No mip generation or resampling occurs.
- Data is tightly packed. Supplied pitch/linear-size fields must match computed
  top-level extents. Missing advisory caps/pitch/mipmap flags do not prevent
  bounded parsing; conflicting pitch/linear-size flags do.

Zero dimensions, bad magic/header sizes, excessive mip counts and truncated
headers/payloads fail. Unknown pixel formats/flags, padded rows, trailing data,
DX10 headers, arrays, cube/volume textures, DXT2/4 premultiplied formats, RGBX,
24-bit pixels, luminance and other compressed encodings are unsupported. Reserved
header words are ignored; extra caps/topologies are rejected. Unsupported does
not necessarily mean the source file is corrupt.

Default limits are 16384 per dimension and 256 MiB of total input. Callers may
supply different limits; checked arithmetic still bounds every mip range and
32-bit size_t overflow. There are at most 32 mip descriptors. The CLI enforces the
same byte cap before reading. Conversion allocates payload storage plus bounded
metadata; allocation failure returns a resource error. Input and output coexist
while converting, so the byte cap is not a total process-memory cap.

## Interpretation and ownership

Legacy DDS does not establish a material's color meaning. Callers must specify
linear or sRGB; the choice labels the image without changing channel bytes.
Normal-map conventions, alpha-test/blend decisions, shader semantics and BC1
opaque-versus-cutout usage are not inferred. Those need per-game material evidence
before later conversion work. No silent linear/sRGB default or replacement texture
is provided.

`aether_formats::inspect_dds` is allocation-free and returns wire encoding plus
absolute source ranges. It borrows input only during the call. It does not expose
pixel pointers or depend on scene/rendering.

`aether_assets::convert_dds` creates `scene::Image`, whose only dependencies are
standard C++ types. Image offsets address its owned payload buffer; row pitch is
bytes per pixel row, or per block row for BC formats. Mips retain source order.
The conversion result also owns a separate provenance sidecar with game profile,
source label and original mip ranges. Labels are limited to 4096 bytes. Callers
may discard or destroy source buffers after the call. Source archive discovery,
record-to-texture links and persistent content identities are not implemented by
this converter. Provenance sidecars must remain associated by future scene assembly.

Moving the result preserves ownership. Concurrent const readers are safe; callers
must synchronize mutation. Public values are immutable by convention, not validated
again after arbitrary caller mutation. Renderer consumers need only `aether_scene`,
not formats/assets. A compile-only test enforces the scene header include boundary.

## Evidence and licensing

Reviewed 2026-11-28. Independently implemented from layout facts in Microsoft's
[DDS header reference](https://learn.microsoft.com/en-us/windows/win32/direct3ddds/dds-header),
[pixel format reference](https://learn.microsoft.com/en-us/windows/win32/direct3ddds/dds-pixelformat),
and [DDS programming guide](https://learn.microsoft.com/en-us/windows/win32/direct3ddds/dx-graphics-dds-pguide).
These describe header fields, masks, FourCCs and mip/block layout. No external
implementation, prose, fixtures or schemas were copied. Documentation licensing
must be reviewed before any future copying; this work adopts no external code
and adds no dependency. Fixtures are locally authored bytes only.

See [ADR 0006](decisions/0006-neutral-texture-conversion.md),
[compatibility](COMPATIBILITY.md), and [verification](validation/AETHER-M3.md).
