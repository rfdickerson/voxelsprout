# Installed TES4 mesh validation

The exhaustive static NIF audit remains **Failed**. The pinned local profile
contains 9,459 distinct winning NIF assets. 9,456 parse, including 128 files
with no emitted static geometry. Three files still fail parsing: the old minotaur
model and two obsolete editor-marker formats. Another 37 meshes contain
non-finite data (35 UV cases and two vertex-color cases). These remain failures;
no NaNs were replaced or meshes silently excluded. Sanitized per-file findings
are in [findings.json](findings.json).

The first profile-wide scan had 153 parser failures. The fixes resolve 150 of
those failures with version-correct particle/effect, phantom, legacy animation,
light, extra-data and skin layouts. Decoding these blocks preserves access to
static geometry; it does not implement complete particle or animation playback.
The phantom correction assigns the target link to its collision object:
100-byte phantom plus 10-byte object, rather than 104 plus six. The old combined
size happened to be correct while individual block boundaries were wrong.
Layouts were checked against the [NifTools format specification](https://github.com/niftools/nifxml/blob/develop/nif.xml)
and local source bytes. Synthetic fixtures verify following-block sentinels and
malformed inputs. All 69 optimized CTest targets pass; the audit suite contains
32 test cases with additional version/block/winding subcases.

## Reproduction

Use a local content-profile JSON with explicit absolute archive paths, the
installed data root and loose/mod layer order. Include every installed mesh
archive to audit unplaced and DLC assets too; a profile containing only the
base mesh archive cannot certify other archives. Resolve winning bytes through
the production asset source, rather than selecting an arbitrary archive entry.

```bash
build-linux-relwithdebinfo/odai_bethesda_probe --mesh-asset-audit \
  /path/to/local-profile.json /path/to/meshes.json
ctest --test-dir build-linux-relwithdebinfo --output-on-failure
```

The command writes per-asset provider/content fingerprints, block inventory,
parser diagnostics, geometry counts and per-shape winding statistics. It returns
nonzero on parsing, rejected geometry, non-finite geometry or source-indexing
failures. The local report/profile/manifest are in `captures/tes4-mesh-audit/`.
No game payloads are committed. The report enumerates NIF files; full SpeedTree
geometry remains outside this static NIF decoder and uses the existing fallback.
Empty static models require separate skeleton/collision/effect interpretation.
Texture binding, animation and scene assembly remain separate acceptance gates.

## Winding and the Market view

Synthetic expected-index checks cover alternating strip winding across
repeated-index stitches, explicit clockwise stencil faces, negative node scale,
and cancellation when both inversions apply. Mixed/two-sided surfaces are not
flipped triangle by triangle. The full scan finds zero single-sided shapes with
at least two opposed faces and opposed area exceeding three times aligned area.
Two shapes use the existing whole-shape normal-based repair. Normal agreement
alone does not prove every authored front face or material policy correct.

The Market paving NIF emits all three shapes and 7,977 triangles, with no
rejected indices. Its cobblestone faces agree with authored normals. The dark
recesses to the right of the starting camera remain with culling disabled;
water-normal debug shading identifies those pixels as water. The retail
ICMarketDistrict03/04 records explicitly contain XCLW=3450 and the water flag.
These recesses are not evidence of missing street triangles. This finding does
not independently approve every Market landmark or the complete water appearance.

Local evidence contains normal, culling-disabled and water-debug captures at
768x432 logical size, render scale one, plus the Vulkan-validation render log.
The Anvil capability remains Partial: its strict 177-cell audit still has
20 missing texture dependencies, 11 non-finite UV cases and 72 assembly issues.
Required gate/street/castle/harbor comparisons and traversal with eviction and
re-entry remain outstanding.
