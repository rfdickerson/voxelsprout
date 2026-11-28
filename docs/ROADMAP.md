# Aether milestone roadmap

Milestones are acceptance gates, not dates. M0 and the bounded M1 inspection and M2 resolution scopes are implemented and locally verified.
M3 is partial (DDS textures and minimal Morrowind NIF meshes); M4 onward remain planned; their proposed target names and
responsibilities are not placeholders in code. Each feature needs synthetic
fixtures, malformed-input coverage, source provenance, and compatibility updates.

| Milestone | Depends on | Scope | Exit evidence |
| --- | --- | --- | --- |
| M0 — Repository foundation | None | C++23 core reader, CLI, CMake/Ninja, Catch2, CI, architecture and sources | Debug and Release build/tests pass; supported ASan/UBSan tests pass; independent core builds; docs and initial ADRs reviewed |
| M1 — Versioned binary inspection | M0 | Select exact game/version profiles; minimal archive/plugin envelopes per generation; bounded diagnostics | Synthetic valid/truncated/corrupt/unknown-version fixtures for each enabled decoder; headless inspector; no Vulkan dependency |
| M2 — Content resolution | M1 | Master ordering, identities, provenance, overrides, deleted records and unresolved references | Separate TES3/TES4/TES5 synthetic load-order cases; deterministic results; explicit unsupported diagnostics; dependency-cycle rejection |
| M3 — Asset conversion | M1, M2 | Narrow NIF/texture/material subsets and neutral scene values | Per-profile supported subset documented; malformed assets rejected; renderer-independent conversion tests; unsupported materials reported |
| M4 — Renderer foundation | M0; M3 for imported scenes | Vulkan 1.4/Slang capability policy, explicit lifetimes and synchronization, minimal drawing | Device capability rejection paths; validation-clean synthetic scene; CPU core builds on hosts without graphics; measured GPU capture |
| M5 — Headless world slice | M2 | Runtime state and first game-specific cell/entity lifecycle | Deterministic headless scenarios; source-to-runtime identity tracing; ownership and scheduling tests |
| M6 — One playable compatibility slice | M3, M4, M5 | One named game profile, minimal movement, collision, interaction, animation/audio and persistence | Local original-game comparisons with exact patch/load order; automated regressions; explicitly bounded playable route |
| M7 — Game semantics and scripts | M6 | Incremental per-game mechanics, dialogue, quests and appropriate script execution | Scenario-level parity for each supported feature; unknown opcodes fail explicitly; no blanket compatibility claim |
| M8 — Three-game expansion and release | M7 per profile | Extend verified slices to all three games, streaming, performance, portability and packaging | Separate acceptance suite and compatibility matrix for each game/version; Windows execution evidence; redistributable package and dependency audit |

M1 selects explicit PC patch/expansion baselines and accepted envelope versions
in [INSPECTION](INSPECTION.md), including classic Skyrim rather than SE/AE.
These are inspection profiles, not verified retail compatibility. The first playable game's order remains a product decision;
Morrowind is a candidate, not an accepted implementation requirement.

Future performance work starts with reproducible Release measurements, not
speculative abstractions. New dependencies and major architecture changes require
an ADR. Original saves and script-extender binaries need separately scoped
milestones if requested. A cleanup milestone must decide the disposition of
legacy sources, documentation, workflows and asset history.

## M0 verification status

Implemented: core, CLI, configurations, synthetic tests, CI definitions and design
documents. Actual local commands and results are recorded in
[validation/AETHER-M0.md](validation/AETHER-M0.md). CI definitions alone are not
proof of a remote CI run or Windows support. No game compatibility is claimed.

## M1 verification status

Implemented within its minimal envelope scope: explicit profiles, version checks,
archive header/index extent summaries, uncompressed plugin framing, absolute
error offsets, headless CLI, synthetic valid/truncated/corrupt/unsupported inputs,
and bounded parser work. Debug, Release and ASan/UBSan verification passed;
core and formats build without tests or graphics dependencies. See
[validation/AETHER-M1.md](validation/AETHER-M1.md).

Full archive validation/extraction, compressed records, XXXX fields, semantic
record interpretation, automatic product detection, streaming large inputs and
retail comparisons remain outside the completed subset. These limitations are
printed/documented, not silently treated as supported.


## M2 verification status

Implemented within the [bounded content contract](CONTENT.md): explicit source
order, master validation/cycles, generation-specific stable identities, owned
source provenance, complete override chains, tombstones and selected reference
diagnostics. Debug, Release and ASan/UBSan suites pass; core, formats and content
build independently without tests or graphics. See [M2 validation](validation/AETHER-M2.md).

Record/reference coverage remains **Partial**: TES3 identities cover STAT/SPEL/NPC_/SCPT/RACE/CLAS/FACT/BODY
(including SCHD script names) and NPC script/spell/race/class/faction/head/hair links, race spells, faction reaction targets and BODY race links; later generations support generic full-plugin identities with REFR.NAME
reference auditing. Special TES3 keys, complete reference schemas, non-ASCII IDs,
injected/light IDs, ignored/partial-form policies and M1 unsupported encodings
remain explicit limitations. No retail content-loading or gameplay claim is made.


## M3 verification status

**Partial:** standalone legacy 2D DDS conversion is implemented for the existing
three profiles: RGBA/BGRA to neutral RGBA8, and DXT1/3/5 to preserved BC1/2/3 mip
payloads. Explicit color-space intent, owned provenance, bounded validation and
headless CLI/unit tests are documented in [ASSETS](ASSETS.md). Debug, Release and
ASan/UBSan passed; see [M3 verification](validation/AETHER-M3.md).

The [minimal NIF mesh subset](formats/nif.md) is now verified for Morrowind 4.0.0.2,
with a single root NiTriShape and geometry data, identity transforms and no
properties. Broader NIF geometry/hierarchies, per-game materials, archive/load-order
asset lookup, content-to-scene integration and retail comparisons remain unimplemented. M3's full exit criteria
are not satisfied; no renderer or gameplay implementation was introduced.

## Requested vegetation workstream

Phase 1 research is recorded in [VEGETATION](VEGETATION.md), including unresolved
generator and placement questions. Phase 2 has a small first slice: initial SPT
wire decoding, TREE/REFR metadata and JSON/corpus inspection. Full SPT decoding
is unfinished. The second slice reads 1014 and the verified level-block wire fields, retaining
opaque splines. The initial tree layout and level/leaf-map counts now have separate validation.
Spline control-point grammar now has bounded interpretation and per-token
provenance. Next: verify curve evaluation and later-section hierarchy with independent evidence.
Phase 3 now has an opt-in authored-texture billboard preview with synthetic GPU
pixel verification. Original atlas/pivot/orientation fidelity and broad scene
coverage remain open. Procedural reconstruction, broader GPU vegetation, faithful
grass and performance acceptance remain separate later phases. No change to
the broader M3 completion status is implied.


The current parity workstream is tracked in [SPEEDTREE-PARITY](SPEEDTREE-PARITY.md).
The latest parser increment reaches EOF across all 113 local assets, retaining
surface/flare/shadow/composite data alongside earlier fields. Opaque payload
interpretation, later-section hierarchy validation and original geometry generation remain unsupported. Better live approximate crowns do not satisfy parity gates.

The requested rendering experiment now has an opt-in decoded branch mesh path
in the legacy importer (ADR 0010), with GPU capture and bounded synthetic tests.
Original spline evaluation, topology/RNG and leaf distribution remain unresolved;
the prototype is not an accepted replacement for compatibility rendering.
