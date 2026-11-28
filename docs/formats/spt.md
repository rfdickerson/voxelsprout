# Legacy Oblivion SPT inspection

Status: wire coverage reaches EOF for all 113 local Oblivion assets, November 28, 2026.
Spline control-point grammar is interpreted separately; spline evaluation and
opaque shadow semantics remain unvalidated. Initial tree structure is
validated separately; later-section hierarchy remains unvalidated. This is not a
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
750,741 decoded bytes. The initial implementation stopped all assets at 1014. The current reader reaches EOF for all 113, retaining opaque payloads, with zero
malformed known fields. This is wire coverage, not fully interpreted trees.
It does not establish correctness of the remaining tails. The profile includes
an explicitly listed expansion texture archive; this is an observation of that
local profile, not a claim about every distribution or mod installation.

The cottonwood asset has a 6,329-byte decoded stream. Its first marker is 1002;
its initial texture is an absolute Windows authoring path ending in
`TreeCottonwoodBark.tga`. The installed bark resolves to a DDS under
`textures/trees/branches/`. Preserve the authored string in the format layer;
texture lookup policy belongs above it. Never open an authoring absolute path.

## Unresolved format work

Branch recursion, spline control points/interpolation, atlas interpretation,
frond generation, collision semantics, wind and LOD behavior remain unsupported.
Later tag families absent from the local corpus remain unsupported. Recognizing a marker does not justify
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

## Parity investigation: leaf, material, LOD and counted-array wire fields

The same public FORMAT notes were consulted for wire facts, independently checked
against the winning local assets. No external implementation/schema was copied.
New shapes (all integers/floats little-endian):

| Tags | Wire payload |
| --- | --- |
| 1007–1012, 7000–7001, 8000–8001, 9000–9001, 9005–9006, 10000–10001 | Markers |
| 1006, 3001, 3008, 8002, 8004, 8007, 8008, 9002, 9007, 9011 | Signed i32, retained without count-driven allocation |
| 3000, 3002, 3004–3005, 3007, 3010, 4002, 4007, 5005, 8006, 9003–9004, 9008–9010, 9012–9014 | Finite f32 |
| 3003, 3006, 3009, 4000, 5006 | Raw byte |
| 4003 | Bounded ASCII path, same rules as 2000 |
| 4001, 4004–4006, 5000–5004 | Three finite f32 values |
| 8003, 8005, 8009 | Thirteen finite f32 values |
| 10002–10004 | Nonnegative i32 quad count, then eight finite f32 per quad |

The 5000-series roles remain uninterpreted; its three-component framing was
corroborated by contiguous decoding through the later known markers in all 113
assets. Values in arrays retain their source order, signs and magnitude; no
coordinate conversion, normalization or atlas rotation is inferred. JSON uses
numeric arrays and retains each envelope's offset/size. `max_array_values`
defaults to 65536; counted-array multiplication and available bytes are checked
before allocation. Negative/over-budget counts and nonfinite components fail.
Fixed vectors obey the same value budget. EOF still means wire coverage only.

All 113 local assets now reach 11000 without malformed known fields, preserving
631092 of 750741 bytes as a decoded prefix. There are 407 leaf-map records and
339 thirteen-value material records. Every provider/fingerprint matches the prior
audit. Cottonwood reaches offset 5397, with 932 bytes still unsupported. The
counted 10002–10004 arrays are reference-documented and synthetic-tested only:
none occurred before the unsupported boundary in this corpus. Do not claim that
this increment recovered retail atlas coordinates. All 113 trees still have
unsupported tails and **zero** have verified geometry generation.

Earlier tag-3000 boundary statements above describe the previous increment.
That increment reached 11000; the next historical boundary was 15000 (below). Spline semantics, hierarchy, procedural generation,
seed selection and later sections remain unresolved; see [parity gates](../SPEEDTREE-PARITY.md).


## Wind, collision and frond wire increment

The historical FORMAT reference above documents these additional payload shapes.
They were implemented independently; no external implementation or SDK was copied.

| Tags | Wire payload |
| --- | --- |
| 11000–11001, 12000–12001, 13000–13001, 14000–14001 | Zero-payload markers |
| 11002, 13002–13004, 13006, 13008–13009, 14007–14008 | Signed i32 |
| 12002, 12003, 12004 | Four, five, six finite f32 values respectively |
| 13005 | Bounded length-prefixed opaque spline bytes |
| 13007 | Raw byte |
| 13010–13013, 14003–14006 | Finite f32 |
| 14002 | Bounded ASCII path, same rules as 2000 |

The reference associates 12002–12004 with sphere/capsule/box collision data.
The reader preserves component order and negative positions; it does not infer
box conventions, coordinate transforms, positive dimensions or runtime collision
validity. Frond profile bytes remain uninterpreted. Declared counts do not drive
allocation or certify hierarchy. Wind is retained data, not simulated behavior.

All 113 local assets reach **15000**, with zero malformed known prefixes.
The decoded prefixes cover 684251 of 750741 bytes. All contain the wind and frond
sections, including 113 opaque frond profiles and 113 texture paths. Nine contain
one sphere and one capsule each. No box was observed: box framing has reference
and synthetic evidence only. Every prior field and provider/fingerprint compares
equal to the previous report. Unknown tails still stop without resynchronization.
Geometry generation, spline grammar, hierarchy and faithful rendering remain
unsupported.


## Surface, flare, shadow and composite wire increment

The same historical FORMAT reference documents the following wire shapes. The
reader was independently extended; no external code, schema or SDK was copied.

| Tags | Wire payload |
| --- | --- |
| 15000–15001, 16000–16001, 18000–18001, 19000–19001, 20000–20001 | Markers |
| 15002, 20003–20004, 22000 | Raw byte |
| 15003, 16002, 16004–16012, 16014, 21000–21001 | Finite f32 |
| 16003, 16013 | Signed i32 |
| 18002–18004 | Three finite f32 values |
| 18005, 20002 | Bounded ASCII texture path |
| 19002 | Exactly four opaque bytes, no length prefix |
| 20005 | Eight finite f32 values, no count prefix |

The reference leaves 19002's integer/float interpretation unresolved, but both
candidate wire layouts occupy four bytes. Retain its bits in the existing
opaque value kind, including NaN-like bit patterns, with semantics unsupported.
The local values are all zero, which cannot disambiguate the type. Its payload
starts at field offset + 4; length-prefixed spline payloads start at + 8.
Both obey max_blob_bytes. No value is used to drive geometry or lighting.

All 113 assets now reach EOF: 750741 bytes covered by the signature and contiguous
field spans, zero malformed fields and zero unsupported tails. Prior decoded
fields and provider/fingerprint objects compare equal. There are 436 tiling/flare
field groups, 113 shadow words, 113 composite paths/quads and 111 leaf-wind scalar
pairs/propagation bytes. These are observed counts, not hierarchy guarantees.
This does not establish which composite quad applies to which rendered surface.

The corpus tool now exits 0 for this profile, meaning known wire shapes at EOF.
JSON continues to report generation_supported:false and opaque payloads retain
semantics_supported:false. Modded/newer streams can still stop on unknown tags.
The next work is hierarchy and spline interpretation with reference evidence,
then deterministic generation and original-game comparisons.


## Initial tree structure validation

inspect_spt_tree_prefix is a separate pass over an unchanged inspect_spt result.
It recognizes the documented initial layout through the first 1001 marker,
including ordered settings, level blocks, leaf rules/maps and the 5000 block.
The evidence is the historical FORMAT hierarchy notes plus contiguous agreement
in all 113 local assets. No external implementation was copied.

Declared signed level/map counts must be nonnegative and match actual blocks.
The validator walks existing fields, never loops or allocates by an input count.
It returns first-field/count and byte offset/size for each level and leaf map;
those ranges include both markers and refer to the original inspection, retaining
provider/fingerprint provenance at the caller. No trunk/branch/leaf roles or
parent-child generator relationships are inferred from level indices.

A different ordering or unexpected tag yields unsupported_feature, absent fields
at EOF yield truncated, and count disagreements yield invalid_format at the
count tag. Unknown tails before completion prevent validation. Tails after the
initial closing marker are outside this pass. Zero counts are structurally
accepted, not certified as meaningful trees. Caller-supplied field ranges are
checked for contiguous, bounded arithmetic; the input contract otherwise expects
wire-parser output, not a second independent payload validator.

JSON adds tree_structure with scope initial-tree-prefix. A successful report
contains validated_bytes, levels and leaf_maps; an unsuccessful report contains
status unvalidated and an error/offset/context. The wire inspection status and
CLI exit code retain their existing meanings. Both scopes continue to report
generation_supported:false. A structurally rejected but wire-readable file can
therefore still exit 0; inspect tree_structure when assessing this gate.

Local results: 113 accepted initial sections, 436 levels, 407 leaf maps,
594932 bytes through the initial closing markers. Wire fields and all provider
objects are unchanged. Later-section hierarchy, spline interpretation, per-level
roles, seed/RNG and geometry generation remain unsupported.


## Verified spline control-point interpretation

decode_spt_spline independently decodes the text retained for tags 6000–6007,
6017 and 13005. The original field bytes remain authoritative and unchanged.
Evidence: [spttools README](https://raw.githubusercontent.com/anahuj/spttools/master/README)
identifies position, tangent and weight components and endpoint/knot ordering.
All 4037 local payloads independently match the accepted grammar. This does not
establish the procedural runtime's evaluation algorithm.

Accepted grammar is whitespace-separated:
BezierSpline, three finite decimal header numbers, opening brace, unsigned
point count, five finite numbers per point, closing brace, optional whitespace.
Point numbers represent x/y position, u/v tangent and weight. Counts must be at
least two; first/last x are 0/1 and intermediate x are nondecreasing. Equal x
is retained. Space/tab/CR/LF are accepted. Decimal signs/exponents are accepted;
embedded NUL, non-ASCII, commas, hex syntax, nonfinite values, overflow/underflow,
missing/extra tokens and unsupported markers fail explicitly. These restrictions
define this supported subset, not every possible SpeedTree authoring version.

The parser uses locale-independent from_chars, bounded byte/point budgets
(default 65536/4096), source-envelope overflow checks and a minimum-input check
before reserving storage. Errors and every decoded numeric token have absolute
byte offsets. Each scalar retains its exact token length; the field/payload
ranges and original bytes preserve spelling/whitespace independently of float
rounding. Header values remain ordered header_parameters: roles and scaling are
not guessed. Tangents/weights are preserved without normalization or clamping,
including negative weights/nonunit vectors; this is not evaluation validation.

JSON adds splines beside the unchanged wire fields. Each entry references its
field index and reports control-points-decoded or uninterpreted with a diagnostic.
Decoded entries include payload ranges, header_parameters and named position,
tangent and weight values with source spans. Numeric JSON uses float round-trip
precision. evaluation_supported is always false. Wire status/exit codes still
describe wire parsing, so an uninterpreted spline does not erase its source bytes
or change a known-prefix-at-eof report into a wire error.

Local corpus: 4037 splines, 8673 control points; point-count distribution
2:3506, 3:476, 4:45, 5:7, 6:3. All 113 providers/fingerprints, wire field arrays
and initial-tree structure reports compare equal to the preceding audit.

Not implemented: header remapping/variance application, weight-to-handle scaling,
x inversion, duplicate-knot evaluation, endpoint extrapolation, original lookup
sampling/rounding, RNG interaction or geometry generation. General Bezier
mathematics alone would not verify these legacy runtime choices. No external
implementation or SDK was copied; only documented format facts and local
observations informed this independently written parser.
