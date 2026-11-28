# Legacy Oblivion SPT inspection

Status: bounded initial and level-block wire fields, November 28, 2026. This is not a
complete SPT parser or procedural tree generator. See [vegetation](../VEGETATION.md).

## Evidence and supported subset

The independent reader requires explicit `Profile::oblivion`. It accepts a
little-endian tag 1000, length 12 and the exact 12 ASCII bytes `__IdvSpt_02_`.
The signature does not establish an SDK revision or distinguish every game.
Bare signatures accepted by the old approximation are intentionally unsupported.

The initial layout was checked against local installed assets and compared with
[spttools format notes](https://raw.githubusercontent.com/anahuj/spttools/master/FORMAT).
The stream has **tag-specific payloads**, not a generic tag-length-value envelope.

| Tag | Implemented wire value |
|---|---|
| 1001–1005 | Zero-payload markers, retained without hierarchy interpretation |
| 1014 | Signed little-endian i32 declared level count; retained, not used for allocation |
| 1015–1017 | Zero-payload markers |
| 6000–6007, 6017 | u32 byte length followed by opaque spline payload |
| 6008–6009 | Signed little-endian i32 values |
| 6010–6014 | Finite little-endian f32 |
| 6015–6016 | Raw byte values, not coerced to booleans |
| 2000 | u32 byte length and ASCII texture path; optional final NUL |
| 2001, 2003, 2006, 2007 | Finite little-endian f32 |
| 2002 | One raw byte; meaning not inferred |
| 2005 | Little-endian u32 seed |

Other tags stop inspection at their starting offset. No guessed length,
resynchronization, printable-string scan or search for plausible subsequent
headers is used. Unknown bytes remain in the caller's original asset snapshot.
Reaching EOF means only that this prefix used known wire shapes: hierarchy,
required sections, geometry and semantic completeness have **not** been validated.

Default budgets: 16 MiB input, 4,096 fields, 65,536 bytes per texture string and separately per opaque spline payload.
Short known payloads, oversized lengths and nonfinite floats produce structured
errors. The implementation performs explicit little-endian reads, including
unaligned values after byte fields. Offsets and sizes include tag framing.

## Independently observed corpus

The local base-game audit profile exposes 113 winning `.spt` paths, totaling
750,741 decoded bytes. The initial implementation stopped all assets at 1014. The expanded reader
now passes their level blocks and stops all 113 at **3000**, with zero malformed
known prefixes and zero fully decoded trees.
It does not establish correctness of the remaining tails. The profile includes
an explicitly listed expansion texture archive; this is an observation of that
local profile, not a claim about every distribution or mod installation.

The cottonwood asset has a 6,329-byte decoded stream. Its first marker is 1002;
its initial texture is an absolute Windows authoring path ending in
`TreeCottonwoodBark.tga`. The installed bark resolves to a DDS under
`textures/trees/branches/`. Preserve the authored string in the format layer;
texture lookup policy belongs above it. Never open an authoring absolute path.

## Unresolved format work

Branch recursion, spline control points/interpolation, leaf atlas coordinates,
frond descriptors, collision primitives, wind and LOD sections remain opaque.
The next research boundary is tag 3000. Recognizing a marker does not justify
interpreting hierarchy-sensitive tags elsewhere in a tree. Seed-to-geometry
mapping and exact generator version remain unverified. A modern SDK is not an
assumed reader for this stream.

No third-party implementation or tag dictionary was incorporated. spttools is
GPL-labelled reference material; exact redistribution terms must be reviewed
before any reuse. See [references](../REFERENCES.md).

## Tag 1014 investigation and level-block increment

The same historical FORMAT reference identifies 1014 as an integer count and
1015–1017 as block markers; it describes the scalar and length-prefixed shapes
listed above. Those are wire-layout facts, not a copied implementation. The
reader was independently extended and checked against local assets. No external
code, schema or SDK was imported; licensing constraints remain unchanged.

Local corpus observations: 85 assets declare four levels, 22 declare three, and
6 declare five. All 113 have matching numbers of 1016/1017 blocks before 1015.
The accepted prefix now totals 506,741 bytes across the corpus. The 3,924 spline
payloads range from 66 to 300 bytes and begin with `BezierSpline ` in this sample.
Cottonwood's 1014 starts at offset 123 and declares four; its first block begins
at 131, first spline envelope at 135 and closing marker at 1201. These observations
corroborate framing, not the exact generator semantics or all possible versions.

Spline payloads are retained as opaque bytes, including whitespace, NUL and
non-ASCII data. No grammar, interpolation, numeric control-point interpretation,
or branch/leaf role is inferred. JSON encodes these values as objects with
`encoding: "hex"`, `semantics_supported: false`, and exact `data` bytes. The field
`offset` and `size` identify the entire source envelope; payload starts at offset
+ 8. Provider/fingerprint provenance is unchanged by decoding.

Counts/segment fields retain signed values without allocating or iterating by
them. Count-to-marker agreement is an observed corpus property, not currently
a parser guarantee. Negative or extreme integers can therefore be inspected;
this does not certify a valid tree. Missing/misordered markers are likewise not
validated by this wire-prefix API. Unknown tags stop immediately, including
inside a level block; no closing marker is sought to resume parsing. Empty or
non-text spline payloads retain their bytes but carry no semantic support claim.
