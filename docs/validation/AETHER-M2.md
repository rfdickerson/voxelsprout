# Aether M2 verification — 2026-11-27

## Build and unit tests

Executed Linux GCC builds using the existing Ninja Debug, Release and sanitizer
configurations and the offline Catch2 3.8.1 source dependency. No dependencies
were added. Final builds completed successfully without compiler warnings. An initial GCC
Release warning in synthetic NPCS construction was resolved by writing into a
fixed-size buffer; all configurations were rebuilt and retested afterward.

```sh
cmake --build --preset aether-debug --parallel 4
ctest --preset aether-debug
cmake --build --preset aether-release --parallel 4
ctest --preset aether-release
```

Both CTest runs: **10/10 passed**. The content Catch2 executable additionally
reported **3158 assertions in 21 test cases**, all passed. Its synthetic cases
cover all three profiles, local versus global master order, transitive masters,
cycles/missing/duplicate/misordered inputs, stable identities, complete revision
history, deletion/resurrection, forward/unresolved references, source ownership,
offsets, malformed metadata, resource limits and byte mutations. The content CLI
CTest invokes 27 positive/negative command checks across the three profiles.
Existing core and M1 inspection regressions remain passing.

## Sanitizers

```sh
cmake --build --preset aether-sanitize --parallel 4
ctest --preset aether-sanitize
```

**10/10 passed**, with ASan, UBSan and leak detection enabled. Execution used the
approved untraced host context because LeakSanitizer cannot operate under the
sandbox tracer. No sanitizer was disabled; no sanitizer findings were reported.

## Independent libraries

```sh
cmake -S . -B build-aether-core -G Ninja -DBUILD_TESTING=OFF \
  -DAETHER_FETCH_CATCH2=OFF -DCMAKE_CXX_COMPILER=/usr/bin/g++
cmake --build build-aether-core --target aether_core aether_formats aether_content -j 4
```

Configure and all three library targets passed without graphics or Catch2.
CI definitions now include the independent content target and automatically run
the new unit/CLI CTest cases in existing Linux/Windows jobs. No remote CI or
Windows execution is claimed.

## Decisions, assumptions and limits

[ADR 0005](../decisions/0005-content-resolution.md) records the dependency boundary,
owned snapshots, profile-scoped stable keys and explicit input order. Callers
supply the correct game profile, source basenames and load order; patch/edition
provenance is not inferred from headers. Original bytes and spelling are retained.

[CONTENT](../CONTENT.md) defines the bounded M2 contract. TES3 identity coverage
is STAT/SPEL/NPC_; selected references are NPC_.NPCS and modern REFR.NAME. Other
modern fields remain opaque. Special identity families, complete reference
schemas, non-ASCII IDs, injected/light/dynamic IDs, partial-form/ignored policies,
compressed records and XXXX need future work. Archive asset lookup is not added.
All fixtures are synthetic; retail compatibility and original-engine behavior
remain unverified. No proprietary data or external implementation was imported.

The next identity/reference families and first playable game remain prioritization
questions; no future subsystem abstractions were created to preempt those choices.


## Continuation: TES3 script identity and attachment resolution

Verified 2026-11-27 after adding SCPT SCHD identity extraction and NPC_ SCRI
reference auditing. The earlier counts above describe the initial M2 checkpoint.
The current content suite passes **3459 assertions in 26 cases**; the CLI suite
now performs **31 checks**. New regressions cover typed script/spell separation,
case folding, provenance, deletion/restoration, forward and missing/deleted links,
optional empty attachments, malformed/duplicate headers and links, every truncated
script fixture prefix, and generation isolation.

Executed `cmake --build --preset` and `ctest --preset` for `aether-debug`,
`aether-release`, and `aether-sanitize`: **10/10 CTest targets passed in each**.
Sanitizers retained ASan/UBSan and leak detection and ran outside the traced
sandbox. All three build logs contain no warnings/errors. Rebuilt independent
`aether_core`, `aether_formats`, and `aether_content` targets successfully with
BUILD_TESTING off. `git diff --check` passed.

Script bodies and non-identity SCHD fields remain opaque. Script execution and
full script validation are unsupported; resolution is not a loadability claim.
Other TES3 identity families and reference schemas remain partial. Existing
Oblivion/Skyrim synthetic cases passed; retail/Windows verification was not run.


## Continuation: TES3 race, class, faction and NPC links

Verified 2026-11-27. Added typed NAME identities for RACE/CLAS/FACT, NPC_
RNAM/CNAM/ANAM links and RACE NPCS spell links. Existing source ownership,
master validation, whole-record ordering and revision histories are unchanged.
Synthetic regressions cover case-insensitive overrides, deletion/restoration,
source bytes/labels/offsets, typed forward/missing/deleted targets, repeated race
spell links, duplicate and malformed fields, optional faction membership,
truncated records and record/generation-specific field meanings.

Reused the configured Ninja builds and executed `cmake --build --preset` followed
by `ctest --preset` for aether-debug, aether-release and aether-sanitize.
All **10/10 CTest targets passed in each configuration**. Content Catch2 passed
**3762 assertions in 31 test cases**; content CLI now performs **34 checks**.
Build logs have no compiler warnings/errors. ASan/UBSan and leak detection stayed
enabled; sanitizer execution used the approved untraced context. Independent core,
formats and content targets rebuilt successfully without tests or graphics.
`git diff --check` passed.

This remains a selected-field audit: absent NPC race/class fields do not establish
NPC validity, while present empty IDs fail. Faction reactions, head/hair links,
statistics and game mechanics remain opaque/unsupported. No retail data, Windows
execution or remote CI run was used as evidence. Source/licensing references and
the accepted subset are recorded in CONTENT and REFERENCES.

## Continuation: faction reactions and NPC head/hair links

Verified 2026-11-27. Added BODY named identities, NPC BNAM/KNAM BODY references,
and FACT ANAM/INTV reaction pairs. Reaction metadata retains each target, signed
int32 value, reference index and value offset; repeated targets are not collapsed.
The CLI prints reaction values and both offsets for each revision. Source bytes,
spelling, load order and override/deletion histories remain preserved.

Rebuilt and executed Debug and Release suites: **10/10 CTest targets passed each**.
Rebuilt and executed ASan/UBSan with leak detection in the approved untraced
context: **10/10 passed**. Content Catch2 reports **3990 assertions in 36 cases**;
content CLI now has **39 checks**. Synthetic regressions cover signed limits,
repeated/self/forward/missing/deleted reaction targets, pair validation and
truncation, typed head/hair targets, BODY identity errors, source offsets,
load-order changes, deletion/restoration, clearing references, malformed/empty
links and generation isolation. No proprietary fixtures were used.

An initial GCC Release warning in the fixture subrecord vector insertion was
removed by appending payload bytes individually. All configurations were rebuilt
and retested after that change; final build logs contain no warnings/errors.
Independent core/formats/content targets built successfully without graphics or
tests. Diff whitespace checks and local documentation link checks passed.

Reaction aggregation/gameplay, head/hair suitability, BODY FNAM race references,
mesh validation and full record schemas remain unsupported. Empty head/hair links
have no target; that is not evidence of a renderable NPC. Windows, remote CI and
retail behavior remain unverified. See CONTENT for the precise accepted contract
and REFERENCES for the independent implementation's source/license provenance.

## Continuation: BODY race references

Verified 2026-11-27. TES3 BODY FNAM now yields a typed RACE reference, retaining
original spelling, source bytes and absolute payload offsets. Empty/absent links
have no target; duplicates and malformed nonempty identifiers fail. Existing
whole-record overrides, load order and deletion rules apply without fallback.

Executed build and CTest presets for Debug, Release and ASan/UBSan: **10/10 passed
in each configuration**, with leak detection enabled in the approved untraced
context. Content Catch2 passed **4115 assertions in 39 cases**; CLI coverage now
has **42 checks**. New synthetic tests exercise typed/forward/missing/deleted race
targets, load-order reversal and restoration, provenance, clearing overridden
links, empty/malformed/duplicate fields with offsets, truncation, deleted owners,
and record/generation isolation. All build logs contain no warnings/errors.
Independent core/formats/content libraries built without graphics or testing.
`git diff --check` passed.

This is reference coverage only: BODY BYDT suitability, race/gender compatibility,
mesh validity and full record semantics remain unsupported. No retail data,
Windows execution or remote CI run was used. Source evidence and license notes
are recorded in CONTENT and REFERENCES. No dependency or architecture change
was needed; the existing typed-reference contract is reused.
