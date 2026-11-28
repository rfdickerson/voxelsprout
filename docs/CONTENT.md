# Milestone 2: content resolution

`aether_content` resolves a caller-supplied, ordered set of plugin byte buffers.
It depends on `aether_formats`; the latter remains independent of content and
Vulkan. No runtime simulation, asset extraction or game mechanics are introduced.
The supported identity/reference subset is explicit below. Passing resolution
does not certify a plugin's gameplay semantics or all its references.

## Headless CLI

```sh
./build-aether-debug/aether resolve --profile morrowind Base.esm Patch.esp
./build-aether-debug/aether resolve --profile oblivion Base.esm Patch.esp
./build-aether-debug/aether resolve --profile skyrim-classic Base.esm Patch.esp
```

Supply files in their intended load order. The CLI uses each path's basename as
its plugin name and preserves the full argument as provenance. It never reads
`plugins.txt`, file timestamps, or missing masters automatically. It never sorts
files or changes master lists. Missing dependencies, cycles, duplicate names,
misordered masters, malformed metadata and unsupported identity policies fail
explicitly. The existing `inspect` commands retain their M1 behavior.

Output includes source order, original names/paths, stable record keys, every
revision's source/offset/size/raw flags/raw FormID, deletion state and selected
reference diagnostics. Exit 0 means the selected resolution/reference checks
passed; 2 means invalid arguments, 3 file I/O failure, and 4 resolution failure or
unresolved references. Every successful report states its limited coverage.

## Identity and provenance contract

A `Resolution` belongs to exactly one explicit game profile. To persist keys
outside a snapshot, pair each `Identity` with `Resolution::profile`; keys are not
cross-game identifiers. Source names compare with locale-independent ASCII case
folding, while original spelling and provenance strings remain preserved.
Only ASCII basenames are accepted for source/master names. Path separators,
control characters, non-ASCII encodings and names over 255 bytes are rejected.

The result owns copies of all source bytes and metadata. Inputs are borrowed only
during `resolve()` and must remain immutable for that call. Moving the result or
destroying input buffers does not invalidate offsets. Treat the returned value as
an immutable snapshot; modifying its public vectors/bytes can invalidate indices.
Concurrent const readers are safe; callers synchronize modifications themselves.

`SourceId` is the position in this snapshot's load order, not a persistent ID.
Each revision points to its source metadata entry, then to the on-disk record
index. Original record/subrecord offsets, raw signatures, flags, FormIDs, payloads,
nearest group offsets, file headers and opaque bytes remain available. Header
metadata and declared master sizes are retained without pretending size is an
integrity check. Record indexes preserve on-disk order even though the resolved
map uses sorted stable keys for deterministic iteration.

### Morrowind

The NAME-based identity families are **STAT, SPEL, NPC_, RACE, CLAS, FACT and BODY**. Their key is
`(record signature, ASCII-folded NAME)`, independent of source plugin. Original
NAME bytes remain in the snapshot. Differently cased overrides join one history;
the same name in different typed stores does not collapse into one record.
Missing/duplicate NAME fields and non-ASCII IDs fail explicitly.

A DELE subrecord creates a deletion tombstone. Its presence matters; its payload
is retained without interpretation. The TES4/TES5 deleted header flag is not used
as the TES3 deletion rule. Duplicate DELE fields fail. NPC_ and RACE spell references are
read from 32-byte NPCS fields and target the typed SPEL identity. Full-width
32-byte names and NUL-padded names are supported.

**SCPT** identities use the first 32 bytes of an exactly 52-byte SCHD field,
with key `(SCPT, ASCII-folded script name)`. Full-width or NUL-terminated names
are accepted; bytes after the first NUL remain preserved. Missing/duplicate SCHD,
wrong widths, empty names and non-ASCII identities fail. NAME is never used as a
script identity. DELE preserves a script tombstone just like other supported TES3
families. The remaining SCHD fields, compiled bytes and source text are opaque:
resolution does not validate or execute scripts.

NPC_ SCRI links target SCPT, separately from NPCS links to SPEL. Missing or deleted
scripts produce reference diagnostics. An absent, zero-length or single-NUL SCRI
means no script attachment; duplicate SCRI and malformed nonempty IDs fail. These
optional empty links add no reference entry. A winning NPC override without SCRI
clears its earlier attachment under the whole-record override policy.

NPC_ RNAM, CNAM and ANAM reference RACE, CLAS and FACT respectively. Each field
may occur once. Present race/class identifiers must be nonempty; absent fields
are outside this selected-field audit (success does not certify a valid NPC).
Absent, zero-length or single-NUL faction links indicate no membership. Other
empty/malformed strings and duplicates fail explicitly. Missing/deleted targets
produce the existing reference diagnostics with source and absolute field offset.
A repeated NPCS spell entry remains a separate reference, preserving its offset.

These field mappings apply only to their documented record/generation: FACT RNAM
rank text is opaque, not a race reference. Race/class statistics and other
payload semantics are not validated or resolved.

NPC_ BNAM/KNAM head/hair links target BODY. Absent, zero-length or single-NUL
fields carry no target; duplicate fields and malformed nonempty names fail.
BODY uses typed NAME identity and DELE tombstones. This checks identity presence
and deletion only, not BYDT head/hair suitability, mesh validity, race/gender
compatibility, or automatic appearance selection. BODY FNAM now contributes a typed RACE reference for a nonempty identifier.
Absent, zero-length and single-NUL FNAM fields carry no target. Duplicate FNAM
fields (including empty duplicates), malformed strings and non-ASCII IDs fail.
Only live winning BODY records contribute the active audit; original spelling,
raw bytes and absolute payload offsets remain in revision metadata. A winning
BODY override without FNAM clears the prior association. Missing/deleted races
produce the usual reference diagnostics; no race fallback is inferred.
FNAM in other record families or generations retains its existing interpretation. Empty appearance links do not certify a renderable NPC.

FACT ANAM reaction targets must be nonempty and immediately followed by a
four-byte INTV signed little-endian value. Missing/misordered/wrong-sized pairs
and unpaired INTV fail. Each pair contributes a typed FACT reference and a
`FactionReaction` containing its reference index, signed value and INTV payload
offset. Raw bytes retain both subrecord headers and original target spelling.
Repeated targets, self references, negative values and full int32 limits are
preserved in on-disk order. No duplicate-target aggregation, clamping, symmetry
or gameplay reaction calculation is applied; this is wire metadata and target
auditing. CLI revision output includes reaction target/value/offsets.

As with other fields, only active winners contribute reference diagnostics.
A winning faction override replaces its entire reaction list; it does not merge
with earlier lists. Deleted owner records keep raw bytes without auditing stale
links. Superseded live reaction metadata remains accessible in source history.

CELL/FRMR placements, dialogue INFO, terrain coordinate keys, numeric-index
families, script execution, other NAME-based families and non-ASCII identities are not yet
supported. They are rejected by metadata extraction, not flattened into guessed
NAME or FormID keys. This is partial TES3 record coverage, not full world loading.

### Oblivion and classic Skyrim

Full-plugin FormIDs are mapped in the **declaring file's MAST namespace**. A high
byte below the number of masters selects that master; equality selects the file
itself. The low 24 bits are the object number. The stable key is
`(canonical origin plugin name, object number)`; it does not contain the current
global load index. Reordering unrelated plugins cannot change that key.

For example, with global order `A.esm, B.esm, C.esp` and C's declared masters
`B.esm, A.esm`, C's `00000800` refers to B, `01000800` to A, and `02000800` to C.
Transitive dependencies never occupy implicit slots. The original FormID and
master declaration order are retained; no on-disk identity is rewritten.

Generic nonzero full-plugin record identities are supported without interpreting
their payloads. Overrides must retain the originating record's signature and an
originating record must already exist. Injected records, null record IDs, zero
object numbers, out-of-range/0xFF indexes and more than 254 masters are rejected.
Ignored records are rejected until their policy is implemented. Skyrim partial
CELL/DIAL/WRLD forms are rejected rather than incorrectly replacing inherited
fields. ESL/light/dynamic formats and M1-unsupported encodings remain unsupported.

Deletion uses header flag 0x20. Selected reference checks cover the four-byte
NAME base FormID in live REFR records. A missing, duplicate or wrong-sized NAME
fails. These checks resolve target presence/deletion, not whether the target is a
valid gameplay base type. Other signatures and reference fields remain opaque;
a successful generic record index is not semantic support for that record type.

## Ordering, overrides and reference diagnostics

MAST must be followed by an eight-byte DATA in the file header. Duplicate master
names are rejected after case folding. All masters must be supplied, including
transitive dependencies. A bounded iterative graph pass rejects cycles before
checking source order. Every master must precede its dependent. The algorithm
validates the order; it does not generate or repair it.

Each identity retains all revisions in source order. Duplicate identities within
one plugin are rejected, preserving an explicit failure instead of losing an
occurrence. Across files the last revision wins, including deletions. A later
live override may replace a tombstone. This selects whole records; there is no
field merging or automatic patch synthesis.

Reference checks run after all winners are known, so forward references work.
Only active winners contribute the current reference audit. Dangling references
in superseded/deleted revisions remain in provenance but do not make an active
winner fail. Missing targets, deleted targets and null required references are
separate `ReferenceStatus` values. Missing/deleted/null references return a usable
snapshot with diagnostics; callers must inspect `Resolution::references`. The CLI
returns exit 4 for any such finding. Invalid FormID indexes are fatal errors.

`map_form_id()` exposes the same per-source mapping for later decoders. It returns
nullopt for the raw null reference and a stable key for a nonzero reference; it
does not claim the target exists. Morrowind calls are rejected. No hidden master
search, invented fallback record or reinterpretation of opaque fields occurs.

## Bounds and validation

Defaults cap the entire input set at 255 files, 256 MiB of bytes and one million
combined records/groups/subrecords. The M1 64-level group limit remains in effect.
Caller limits can lower quotas; the 255-source full-plugin ceiling is fixed.
Strings are bounded (1024-byte metadata IDs, 255-byte source/master names and
4096-byte provenance labels). The CLI reads input buffers and the resolver owns
snapshot copies, so peak memory exceeds the input-byte budget. Index/map overhead
is additionally bounded by object quotas. Allocation failure is reported as a
resource error; no partial snapshot escapes a fatal resolution failure.

All parsing still uses M1 framing checks. `inspect_plugin` and `index_plugin`
share one traversal, preventing disagreement about accepted envelopes. The former
remains allocation-free; indexes and metadata allocate. Binary fields are decoded
in formats; content only consumes decoded metadata and chooses identity/order.
No file bytes are reinterpreted as C++ structs.

See [verification](validation/AETHER-M2.md), [compatibility](COMPATIBILITY.md), and
[ADR 0005](decisions/0005-content-resolution.md). Windows/retail compatibility remains
unverified; source basenames and patch/edition provenance are caller assertions.

## Evidence and licensing

Reviewed 2026-11-27; no external implementation or architecture was copied.

- [xEdit's master/FormID explanation](https://tes5edit.github.io/docs/8-managing-mod-files.html)
  documents the distinction between file-local master indexes and global indexes,
  including the self index. Aether keeps an origin-name/object key instead of
  synthesizing a global numeric ID.
- [OpenMW's typed store declarations](https://raw.githubusercontent.com/OpenMW/openmw/master/apps/openmw/mwworld/store.hpp)
  and [string identity comparison](https://raw.githubusercontent.com/OpenMW/openmw/master/components/esm/stringrefid.cpp)
  provide evidence for typed TES3 stores and case-insensitive string identities.
- [TES3 STAT](https://raw.githubusercontent.com/OpenMW/openmw/master/components/esm3/loadstat.cpp),
  [SPEL](https://raw.githubusercontent.com/OpenMW/openmw/master/components/esm3/loadspel.cpp),
  [NPC_](https://raw.githubusercontent.com/OpenMW/openmw/master/components/esm3/loadnpc.cpp), and
  [spell-list fields](https://raw.githubusercontent.com/OpenMW/openmw/master/components/esm3/spelllist.cpp)
  establish the selected NAME/DELE/NPCS field roles.
- [TES3 script records](https://raw.githubusercontent.com/OpenMW/openmw/master/components/esm3/loadscpt.cpp)
  provide evidence for the SCHD name layout and DELE; the NPC loader above identifies
  SCRI as its optional script link. Consulted as format evidence only, without
  importing code. Script execution remains unsupported.
- [TES3 races](https://raw.githubusercontent.com/OpenMW/openmw/master/components/esm3/loadrace.cpp),
  [classes](https://raw.githubusercontent.com/OpenMW/openmw/master/components/esm3/loadclas.cpp),
  and [factions](https://raw.githubusercontent.com/OpenMW/openmw/master/components/esm3/loadfact.cpp)
  establish NAME/DELE identities and race NPCS fields. The NPC loader above
  identifies RNAM/CNAM/ANAM targets; FACT RNAM instead holds rank text.
- [TES3 body parts](https://raw.githubusercontent.com/OpenMW/openmw/master/components/esm3/loadbody.cpp)
  establish BODY NAME/DELE identity. NPC BNAM/KNAM fields name head/hair; FACT
  ANAM/INTV pairs supply target and signed reaction values in the linked loaders.
  Aether retains repeated pairs without importing upstream aggregation policy.
- [Wrye Bash record flags](https://raw.githubusercontent.com/wrye-bash/wrye-bash/dev/Mopy/bash/brec/record_structs.py)
  and [Skyrim partial-form flags](https://raw.githubusercontent.com/wrye-bash/wrye-bash/dev/Mopy/bash/game/skyrim/records.py)
  identify later deletion/ignored flags and the special partial-form cases.
- [OpenMW's TES4/TES5 REFR field handling](https://raw.githubusercontent.com/OpenMW/openmw/master/components/esm4/loadrefr.cpp)
  identifies NAME as the base FormID. No loader code was adopted.

Original games remain the behavioral reference. These are community/source facts
used for a synthetic, bounded implementation, not proof of full engine parity.
See [REFERENCES](REFERENCES.md) for source-license constraints.
