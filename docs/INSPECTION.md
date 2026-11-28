# Milestone 1: versioned binary inspection

The headless inspector checks a deliberately small binary envelope contract. It
is not a loader, archive extractor, compatibility validator, or game simulation.
No legacy parser, external implementation, graphics library or new dependency is
linked into the new `aether_formats` target.

## Usage

```sh
cmake --build --preset aether-debug --parallel 4
./build-aether-debug/aether inspect archive --profile morrowind /path/to/Morrowind.bsa
./build-aether-debug/aether inspect plugin --profile oblivion /path/to/example.esp
./build-aether-debug/aether inspect plugin --profile skyrim-classic /path/to/example.esp
```

Files are opened read-only and must be regular files, at most 256 MiB. This
initial memory-bound inspector will reject many large retail archives; streaming
I/O is not implemented. No file extension is trusted for detection. The caller
must supply both kind and profile. Profile selection is an assertion from the
caller, not proof of origin: later games can share the same magic/version.
Unsupported inputs are rejected rather than tried against another game decoder.

Success prints the selected profile, inspection scope, versions, counts and
flags. Archive output also reports the index offset and minimum required index
end. Plugin output distinguishes the declared HEDR count from observed record and
group counts. Diagnostics include the input path, error category, absolute byte
offset and a static context string. Exit codes: 0 inspected within stated scope,
2 invalid arguments, 3 file I/O failure, 4 malformed/unsupported/resource-limited
input. No raw file strings are printed.

## Selected PC profiles

These are M1 inspection targets, not claims of tested game compatibility. The
patch/expansion selections anchor future local verification; synthetic fixtures
cannot establish which release produced a file.

| CLI profile | Selected future retail baseline | Accepted binary envelope |
| --- | --- | --- |
| `morrowind` | PC GOTY 1.6.1820; Tribunal and Bloodmoon included in future verification scope | BSA magic/version `0x100`; TES3 record headers, HEDR 1.2/1.3, plugin type 0/1 |
| `oblivion` | Original PC 1.2.0416; Shivering Isles included; other DLC not yet accepted | BSA 103; TES4 20-byte record/group headers, HEDR 0.8/1.0 |
| `skyrim-classic` | Original 2011 PC line, final 1.9.32.0.8; Dawnguard, Hearthfire and Dragonborn in future verification scope | BSA 104; TES4 24-byte record/group headers, HEDR 0.94/1.70, form versions at most 43 |

Skyrim SE/AE/VR, BSA 105, Oblivion Remastered, Fallout, consoles, and save files
are outside the selected profiles. Header checks cannot reliably distinguish all
files from those products. In particular, neither TES4 magic nor BSA 104 uniquely
identifies Skyrim. Actual game/version detection remains unimplemented.

## Archive contract

Morrowind: require its 12-byte header, bounded file-record and hash-table extents,
and a hash table after the file records. The hash offset is relative to the end
of the header. Gaps (including optional name tables) remain uninterpreted.

Oblivion/classic Skyrim: require the 36-byte header, matching BSA version, a
non-overlapping folder-table offset, bounded folder table, and agreement between
summed folder file counts and the header count. Check a lower bound for file
records and declared name storage. Account for folder-name length prefix bytes
only when names are flagged present. Names absent with nonzero declared name
lengths are rejected. Classic Skyrim console/XMem flags are rejected; those bit
meanings are deliberately not applied to Oblivion. Other flags are reported raw.

**Success validates header/index extents only.** It does not validate directory
entry offsets, individual names, hash ordering/content, overlap between asset
ranges, compressed data, or file payloads. A file truncated after the required
index extents can therefore pass this inspection. This is tested explicitly and
printed by the CLI. Archive extraction and decompression are unsupported, even
when an archive's compression bit is present. No payload is silently substituted.

## Plugin contract

Require the profile's initial TES3/TES4 record, exactly one correctly sized HEDR,
and a supported version. TES3 uses 16-byte record and 8-byte subrecord headers;
later profiles use 6-byte subrecord headers. Walk all uncompressed records,
subrecords and later-generation GRUP envelopes to EOF. Bound each child by its
parent, not merely the file. GRUP sizes include their header; record sizes do not.
Require a zero FormID on the TES4 file header and reject duplicate file headers.
TES3 HEDR save/unknown types, later compressed records, XXXX extended subrecord
sizes, and post-classic Skyrim form versions/light flags return explicit errors.

Everything except HEDR and the selected framing fields remains opaque: signatures
other than file/group headers, group labels/types, record flags, FormIDs, master
names, strings, payload contents and references are not semantically validated.
The original input remains untouched; summaries do not normalize record identity
or create runtime entities. No load order is resolved. HEDR record counts are
advisory and may disagree with observed counts; both are reported.

The parser allocates no memory and borrows input only during the call. A fixed
64-entry group-end stack avoids recursive stack exhaustion. At most 1,000,000
records/groups/subrecords are visited by default; callers can lower the object
and depth budgets through `InspectionLimits`. Raising the depth setting cannot
exceed the fixed 64-level ceiling. All range arithmetic checks capacity before
addition/multiplication, including 32-bit `size_t` overflow paths. Actual 32-bit
execution has not been tested.

## Evidence for layout assumptions

Sources were inspected on 2026-11-27. These links describe facts used to write
independent code, not imported implementations. Upstream branch links can change;
no source reuse or derived-code generation is authorized by this milestone.

| Evidence | Facts used |
| --- | --- |
| [Dave Humphrey's Morrowind format notes](https://github.com/drguildo/MorrowindLib/blob/master/mw_esm.txt) | TES3 record/subrecord header sizes; 300-byte HEDR layout and count offset. |
| [OpenMW version constants](https://raw.githubusercontent.com/OpenMW/openmw/master/components/esm/common.hpp) and [TES3 header description](https://raw.githubusercontent.com/OpenMW/openmw/master/components/esm3/loadtes3.hpp) | TES3/TES4/TES5 version encodings and TES3 plugin versus save type. |
| [BSA Browser format wiki](https://github.com/AlexxEG/BSA_Browser/wiki/BethesdaSoftworksArchive-%28BSA%29) | Morrowind archive header/relative hash offset, Oblivion archive framing, table entry sizes and optional name storage. |
| [Wrye Bash archive header definitions](https://raw.githubusercontent.com/wrye-bash/wrye-bash/dev/Mopy/bash/bosh/bsa_files.py) | Later BSA header field order and console/codec flags. |
| [Wrye Bash Oblivion profile](https://raw.githubusercontent.com/wrye-bash/wrye-bash/dev/Mopy/bash/game/oblivion/__init__.py) and [classic Skyrim profile](https://raw.githubusercontent.com/wrye-bash/wrye-bash/dev/Mopy/bash/game/skyrim/__init__.py) | Archive versions, accepted HEDR versions, classic form version 43. |
| [Wrye Bash record/group headers](https://raw.githubusercontent.com/wrye-bash/wrye-bash/dev/Mopy/bash/brec/mod_io.py), [subrecord framing](https://raw.githubusercontent.com/wrye-bash/wrye-bash/dev/Mopy/bash/brec/basic_elements.py), [record compression flag](https://raw.githubusercontent.com/wrye-bash/wrye-bash/dev/Mopy/bash/brec/record_structs.py) | Later record/group sizes, group size convention, 16-bit subrecord sizes, XXXX extension and compression flag bit 18. |

UESP pages again returned HTTP 403. Their contents were not inferred from search
snippets. Community descriptions are not proof of original-game behavior; retail
comparison is still needed. See [REFERENCES](REFERENCES.md) for license constraints
and [ADR 0004](decisions/0004-versioned-inspection.md) for the scope decision.
