# ADR 0005: Stable identities and owned revision history

Status: Accepted. Date: 2026-11-27.

## Context

M2 must preserve source identity and load-order meaning across three generations.
A FormID's high byte is local to its file's ordered master declarations, whereas
TES3 named records need typed string identities. Last-winner-only storage would
lose override and deletion provenance. Repairing input order would hide errors.

## Decision

Add a CPU-only `aether_content` target over `aether_formats`. Share the existing
inspection traversal with a new bounded record index; decode MAST/DATA and a
small set of identity/reference wire fields in formats. Keep case folding,
dependency lookup, identity mapping and override selection in content.

Require explicit source order and profile. Reject missing/duplicate masters,
cycles and master-after-dependent order. Do not implicitly sort or discover files.
Use typed ASCII TES3 NAME keys for STAT/SPEL/NPC_, and origin-plugin/object keys
for full-plugin TES4/TES5 FormIDs. Keys are scoped by the resolution's profile.
Preserve source names, paths/labels, master order, raw bytes and indexed offsets.

Own snapshots, retain every revision and keep deletion tombstones. Select the
last whole-record revision; reject partial-form/ignored policies we cannot honor.
Resolve selected references only after winners are known. Return missing/deleted/
null findings in the snapshot; the CLI makes them a nonzero exit. Malformed IDs
and graph/format failures return errors without a partial snapshot.

## Consequences

The result is deterministic and independent of input-buffer lifetime. Consumers
can audit exact provenance and request the same file-local FormID mapping. Memory
includes a source-byte copy and bounded index/history overhead. The CLI has no
filesystem mutation or automatic master discovery.

TES3 special identity families, non-ASCII IDs, injected/light/dynamic IDs, full
reference schemas, asset lookup and game rules remain unsupported. Generic
TES4/TES5 identity indexing is not full record-semantic support. Unsupported
identity families fail explicitly; opaque fields retain original bytes and are
excluded from the advertised reference audit. This is a deliberately bounded
M2 foundation with partial record/reference coverage, not full content loading.

No external code or new dependency is adopted. Synthetic tests across each game,
headless builds, Debug/Release checks and ASan/UBSan gate implementation status.


## M2 continuation: script identities and typed references (2026-11-27)

Extend the supported TES3 set with SCPT, decoding its fixed SCHD identity in
formats and using the same typed named-key/history policy in content. Replace
the implicit assumption that every named reference targets SPEL with an explicit
target signature in decoded metadata. NPCS targets SPEL; NPC_ SCRI targets SCPT.
The resolver still applies no script execution or gameplay behavior. Optional
empty SCRI values produce no link; missing nonempty targets remain diagnostics.
This adds no target, dependency or generic schema framework. Original script
headers and bodies remain available in the owned source snapshot.


## M2 continuation: NPC taxonomy links (2026-11-27)

Enable RACE/CLAS/FACT as TES3 typed NAME identities. Decode NPC race/class/faction
links and race spell links with explicit owner-record checks in formats. Reuse
existing typed references, histories and winner selection in content. Absent
fields remain outside the selected-field audit; present race/class IDs must be
nonempty and empty optional faction membership produces no link. No gameplay,
statistic interpretation, new subsystem or dependency is added.


## M2 continuation: reactions and appearance (2026-11-27)

Add BODY to TES3 named identities and NPC BNAM/KNAM as typed BODY references.
Retain each faction ANAM/INTV pair as a FACT reference plus signed wire value and
value offset in source metadata. Preserve repeated pairs instead of choosing a
gameplay aggregation policy. The content resolver still selects whole-record
winners, with no list merging. This adds a concrete metadata value, no subsystem
or dependency. Appearance suitability and reaction gameplay remain unimplemented.
