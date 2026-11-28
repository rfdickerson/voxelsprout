# PERF-004 terrain inventory validation

Validated on 2026-10-07 with RelWithDebInfo against the locally pinned Tamriel
Rebuilt 25.08.12 / Tamriel Data 25.05 profiles described in
[MOD-TES3-001](MOD-TES3-001.md). Profile A selects the released mainland;
Profile B additionally selects TR_Factions.esp. Preview plugins are excluded.

Both profiles pass `odai_bethesda_probe --tes3-terrain-coverage`:

| Winning terrain provider | Height-surface cells |
| --- | ---: |
| TR_Mainland.esm | 2,592 |
| Morrowind.esm | 1,162 |
| Bloodmoon.esm | 144 |
| Total | 3,898 |

The mainland set includes 222 overrides of Morrowind terrain and 2,370 cells
contributed only by TR_Mainland. The full exterior index contains 3,930 cells:
3,898 height surfaces, 20 cells with no LAND, and 12 texture/color-only LAND
records that explicitly declare no heights. No terrain is generated for the
latter two categories. The source LAND flags distinguish these intentional
records from missing or malformed height data; this distinction agrees with
the read-only OpenMW `components/esm3/loadland.hpp` flag definitions.

Every height surface successfully generates all seven geometry reduction levels
and the currently supported stride-two material-preserving imported terrain.
There are zero extraction, derivation, terrain texture-loading, texture-budget,
or texture-binding failures. Cell reports record grid coordinates, contributing
LAND plugins, height ranges, level triangle/error metrics and material paths.
An independent top-level source-record scan found 3,910 winning LAND records.
Its exact sets of height-surface and non-height coordinates match the probe,
including LAND-only entries. Profiles A and B produce identical cell reports.

The optimized `odai_tes3_texture_probe`, `odai_morrowind_terrain_lod_tests` and
`odai_bethesda_import_tests` pass. The synthetic probe regression verifies sparse
islands, negative and expanded coordinates, LAND-only cells, winning LAND/LTEX
overrides, intentional non-height LAND, missing material rejection, malformed
winning-height rejection even when an earlier valid surface exists, deterministic
inventory order and rejection of empty terrain coverage.

Reproduction from the repository root:

```bash
cmake --build build-linux-relwithdebinfo --target odai_bethesda_probe odai_bethesda_import_tests odai_morrowind_terrain_lod_tests -j 4
ctest --test-dir build-linux-relwithdebinfo -R '^(odai_tes3_texture_probe|odai_morrowind_terrain_lod_tests|odai_bethesda_import_tests)$' --output-on-failure
./build-linux-relwithdebinfo/odai_bethesda_probe --tes3-terrain-coverage captures/tr-certification/profile-A.json > captures/tr-certification/terrain-coverage-A.json
./build-linux-relwithdebinfo/odai_bethesda_probe --tes3-terrain-coverage captures/tr-certification/profile-B.json > captures/tr-certification/terrain-coverage-B.json
```

The local reports, independent source inventory with plugin SHA-256 pins, and
probe/report hashes are retained under ignored `captures/tr-certification/` as
`terrain-coverage-{A,B}.json`, `terrain-source-inventory-A.json` and
`terrain-validation.json`. Retail/mod assets and derived meshes are not committed.

This validates inventory and preparation coverage. Cross-cell authored-edge
agreement, visual appearance, near/far motion handoffs, camera-aware error bounds,
cache identity, bounded runtime streaming and the 32-cell performance gates
remain unverified. Materials beyond stride two are not exercised. PERF-004 remains
Partial, and this report does not certify mainland gameplay or quests.
