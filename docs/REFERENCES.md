# Sources and license constraints

Reviewed 2026-11-27. This is a provenance ledger for Milestone 0, not a legal
clearance of the inherited repository. No external engine, parser, schema or
record-definition implementation was copied. The binary reader and synthetic
fixtures were written for Aether. Exact byte-format rules will need per-feature
citations and original-game observations in later milestones.

| Source | Investigated use and finding | License/provenance decision |
| --- | --- | --- |
| [OpenMW repository](https://github.com/OpenMW/openmw) and [license](https://raw.githubusercontent.com/OpenMW/openmw/master/LICENSE) | Existing open-source Morrowind engine; future behavioral comparison source. It is not the normative behavior of the original executable. | Repository license is GPLv3; individual files may have additional notices. Reference only. Do not copy/link code into the MIT foundation without a separate licensing decision. |
| [xEdit repository](https://github.com/TES5Edit/TES5Edit), [license](https://raw.githubusercontent.com/TES5Edit/TES5Edit/dev-4.1.6/LICENSE.txt), and [community overview](https://tes5edit.github.io/docs/2-overview.html) | Plugin inspection and conflict resolution are useful evidence for keeping content resolution separate from byte parsing. | Code license is MPL-2.0. No definitions/code imported. Any future reuse needs file-level license/notice review and an ADR; repository code licensing does not automatically establish documentation licensing. |
| [NifTools nifxml](https://github.com/niftools/nifxml) and [schema documentation](https://github.com/niftools/nifxml/wiki) | Community description of the NIF format and version-conditioned schema vocabulary; relevant to later asset parsing. | Repository carries GPL-3.0. Reference only; no XML copied and no parser generated from it. A future schema/code import requires an explicit licensing decision. |
| [UESP Morrowind format](https://en.uesp.net/wiki/Morrowind_Mod:Mod_File_Format), [Oblivion format](https://en.uesp.net/wiki/Oblivion_Mod:Mod_File_Format), [Skyrim format](https://en.uesp.net/wiki/Skyrim_Mod:Mod_File_Format) | Candidate community format references. Retrieval returned HTTP 403 during M0; their contents were not verified or used to justify binary assumptions. | Content license and page revisions remain to be verified before reuse. Links are discovery leads, not adopted specifications. |
| [Catch2 3.8.1 integration](https://github.com/catchorg/Catch2/blob/v3.8.1/docs/cmake-integration.md) and [license](https://github.com/catchorg/Catch2/blob/v3.8.1/LICENSE.txt) | Unit-test framework; upstream CMake targets support a test-only dependency. | BSL-1.0. Approved dependency under ADR 0003. Preserve upstream notices in any redistributed source. No Catch2 source is committed. |
| [Khronos Vulkan core revisions](https://docs.vulkan.org/spec/latest/appendices/versions.html) | Vulkan 1.4 is the future baseline; promoted features still have feature/property conditions. This motivates an explicit capability policy. | Documentation reference only. No SDK/code imported in M0; review actual SDK/header/tool licenses at renderer adoption. |

## Dependency inventory

The production M0 targets use only the C++ standard library. Tests use Catch2
3.8.1, fetched from
`https://codeload.github.com/catchorg/Catch2/tar.gz/refs/tags/v3.8.1` with SHA-256
`18b3f70ac80fccc340d8c6ff0f339b2ae64944782f8d2fca2bd705cf47cadb79`.
An exact installed package or a user-supplied source directory can replace the
fetch; that supplier is responsible for preserving matching source/provenance.
Catch2 is not linked into the CLI or core. CMake/Ninja/compiler are build tools,
not vendored engine code. CI uses the existing `actions/checkout@v4` convention;
workflow action commit pinning is a future supply-chain hardening decision.

## Rules for future investigation

Record the upstream URL, immutable revision, file, license, reason for reuse and
local modifications before importing external material. GPL reference projects
are not approved dependencies; MPL code is not automatically MIT code. A source
being publicly readable does not grant unrestricted reuse. Keep behavioral
observations separate from implementation copying. Never copy proprietary game
assets, leaked source, or data from original game packages into public fixtures.

The original games remain the behavior reference. Record edition/patch, load
order, inputs, expected observations and deviations for local comparisons.
Community sources may be incomplete or wrong, particularly across generations.
Disagreements require explicit investigation, not invented semantics.

The existing LICENSE remains MIT with its original copyright notice intact.
Legacy vcpkg dependencies, assets and source-history provenance are outside this
M0 audit; they must be reviewed before a combined repository or binary release.

## Milestone 1 evidence and licensing decision

The [inspection evidence table](INSPECTION.md#evidence-for-layout-assumptions)
records the precise upstream files used to confirm format facts on 2026-11-27.
Wrye Bash files carry GPL-3.0-or-later notices. OpenMW remains GPL reference
material. Neither project's implementation, architecture, declarations or tests
were copied or linked. Aether's algorithms and synthetic bytes were authored
independently. No new runtime or build dependency was introduced.

Dave Humphrey's Morrowind format notes (mirrored by MorrowindLib) identify their
author and date but do not establish a reuse license in the document. BSA Browser
wiki content also needs separate license verification before copying text or
code. Both were consulted for layout facts only; no prose, code, schema or binary
fixture was imported. The primary wiki/source links are retained in the evidence
table. UESP retrieval was again blocked. No external implementation adoption is
authorized by ADR 0004, and no proprietary game files were read or added.

## Milestone 2 evidence and licensing decision

The [content evidence table](CONTENT.md#evidence-and-licensing) identifies the
sources consulted on 2026-11-27 for file-local FormIDs, typed TES3 string IDs,
NAME/DELE/NPCS, REFR.NAME and special record flags. OpenMW remains a reference
project with a GPL repository license and file-specific notices; notably the
consulted `components/esm4/loadrefr.cpp` carries a permissive zlib-style notice.
Wrye Bash files carry GPL-3.0-or-later notices. xEdit documentation licensing
still needs review before copying prose. None of those implementations, data,
declarations or documentation text was copied into Aether. This milestone makes
no external code-adoption decision and adds no dependency.

Aether's resolver uses independent value types, bounded indexes and a generic
iterative dependency check, not an imported engine/store architecture. Synthetic
regressions are locally authored. Upstream branch URLs may change; record immutable
revisions and a licensing ADR before any future actual source import. No original
game files were used for M2 verification or committed as fixtures.

M2 continuation (2026-11-27): consulted OpenMW `components/esm3/loadscpt.cpp`
and `loadnpc.cpp` for SCHD identity and NPC SCRI linkage, linked in
[CONTENT](CONTENT.md#evidence-and-licensing). Repository GPL constraints remain
applicable; no implementation, prose or fixtures were copied. No new dependency
or external code adoption is introduced.

M2 NPC-link expansion (2026-11-27): reviewed OpenMW esm3 `loadrace.cpp`,
`loadclas.cpp`, `loadfact.cpp`, and `loadnpc.cpp` for identity and reference field
roles. Links are recorded in CONTENT. These are GPL-project behavioral/layout
references only; no code, architecture, prose or fixtures were copied. No added
dependency or licensing adoption decision is required for this independent work.

M2 reaction/appearance expansion (2026-11-27): consulted OpenMW esm3
`loadbody.cpp`, `loadnpc.cpp`, and `loadfact.cpp` for BODY identity, head/hair
links and faction ANAM/INTV layout. Sources are linked in CONTENT; existing GPL
reference constraints apply. No implementation, aggregation policy, prose or
fixtures were copied, and no dependency was introduced.

M2 BODY race expansion (2026-11-27): rechecked OpenMW esm3 `loadbody.cpp`
(linked in CONTENT) for optional FNAM race identity. Its loader and optional
writer supply format evidence; no source implementation or prose was copied.
Existing GPL reference constraints remain, with no added dependency.


## Milestone 3 texture evidence

Microsoft DDS header, pixel-format and programming-guide references are linked
in [ASSETS](ASSETS.md#evidence-and-licensing), reviewed 2026-11-28. Only format
facts informed the independent implementation; no external code, prose, schemas
or assets were adopted. Review documentation licensing before future copying.
No new dependency or proprietary fixture is introduced.


M3 minimal NIF slice (2026-11-28): [NIF evidence](formats/nif.md#format-evidence-and-licensing)
records Niftools nif.xml and OpenMW framing/node/data readers. Niftools publishes
a GPL-3.0 license and OpenMW has GPL repository constraints; no schema, generated
parser, implementation or binary fixture was imported. Independent code uses
layout facts only. No dependency was added; future adoption needs license review.

## Vegetation investigation (2026-11-28)

- [spttools FORMAT](https://raw.githubusercontent.com/anahuj/spttools/master/FORMAT)
  and [project README](https://raw.githubusercontent.com/anahuj/spttools/master/README):
  historical wire-layout reference, GPL-labelled project. Exact applicable license
  version must be established before any reuse. No code or full schema copied.
- [xEdit TES4 definitions](https://raw.githubusercontent.com/TES5Edit/TES5Edit/dev-4.1.6/Core/wbDefinitionsTES4.pas):
  MPL-2.0 file header; consulted for record field interpretation only, no code copied.
- [Modern SpeedTree export documentation](https://docs.unity.com/en-us/speedtree-modeler/10/importing-to-other-applications):
  contemporary product documentation does not establish legacy SPT compatibility.
  No commercial SDK acquired or linked. SDK distribution/use needs a separate
  licensing decision; modern import support must not be assumed.
- User-installed Oblivion archive/plugin data: read locally to corroborate sizes,
  prefixes and seed multiplicity. Proprietary, not redistributed. Counts and
  supported boundaries are documented in [VEGETATION](VEGETATION.md).

The implementation and synthetic tests were authored independently. This change
introduces no third-party code dependency; the corpus tool uses the already
existing nlohmann JSON and legacy VFS dependencies.

The 1014 follow-up consulted the same spttools FORMAT reference for level/block
wire shapes and corroborated them against 113 local winning assets. No external
implementation or schema was copied. See [SPT evidence](formats/spt.md).

### Normal and height material roles (2026-11-28)

[NifTools PyFFI format documentation](https://www.niftools.org/pyffi/pyffi/formats/nif.html)
identifies Heightmap shader type 3 and the separate BSShaderTextureSet height slot.
Used only as format evidence; no implementation or generated schema was copied.
The existing NifTools licensing boundary remains unchanged. The relief algorithm
is an independently written bounded ray march. Texture bytes remain user supplied.

### SpeedTree parity audit

The additional leaf/material/LOD wire shapes and documented atlas envelopes were
independently implemented using the same historical spttools FORMAT facts and
local byte-span checks. No code, SDK or complete tag schema was incorporated.
[Current official Core documentation](https://docs.unity.com/en-us/speedtree-runtime-sdk/10/core-library-introduction)
describes `.stsdk`; it does not establish legacy SPT generator equivalence. These
commercial documentation references do not grant an SDK redistribution license.
No licensed legacy SDK was supplied in this increment. Original-game or licensed
computed-geometry references remain necessary to validate the planned generator.


Spline interpretation evidence (2026-11-28):
[spttools README](https://raw.githubusercontent.com/anahuj/spttools/master/README)
documents control-point component roles and knot ordering. Consulted as historical
format evidence, corroborated against the user's local corpus. GPL-labelled;
no code/schema copied and no licensing decision authorizing implementation reuse.
Independent parser only. The README does not establish runtime evaluation,
tangent-weight scaling, variance application or sampling semantics.
