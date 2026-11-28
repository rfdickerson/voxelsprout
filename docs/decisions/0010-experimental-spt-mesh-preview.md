# ADR 0010: opt-in decoded SPT mesh preview

Accepted 2026-11-28 for the requested rendering experiment.

The user requested starting to render decoded SpeedTrees before original
generation has been reproduced. Add ODAI_SPT_MESH_PREVIEW=1 as an explicitly
experimental legacy importer path. Default rendering stays unchanged.

Relax ADR 0009's tool-only bridge narrowly: the legacy importer privately links
the independent aether_spt_wire target, now defined regardless of tool builds.
Core/formats remain free of legacy and graphics dependencies. The renderer
receives existing NifModel/ImportedScene meshes, never SPT types. No new package
dependency or original SpeedTree implementation is imported.

The preview validates wire coverage, initial hierarchy and level spline grammar.
It retains source level offsets while generating branch endpoints; existing
scene assembly retains winning model/reference provenance. The prototype uses
header midpoints for length/radius/angle, parent placement windows and capped
frequency. These are experimental policies, not verified spline evaluation:
RNG, scaling, angle conventions, last-level leaf assumption, topology, taper and
foliage distribution are not original-game behavior. Tangents/weights and shape
profiles are not evaluated. Existing approximate leaf atlas/material treatment
and distant billboards remain. All limitations are logged on mesh import.

At most 64 six-sided branch segments plus 64 three-card leaf clusters are emitted:
768 wood and 384 leaf triangles, excluding two distant billboard LODs.
Unsupported structure/splines fail explicitly; the preview does not silently
fall back to a compatible geometry claim. Generated preview geometry contributes
no gameplay collision. A dedicated -spt-mesh-preview-v2 cell-cache namespace
prevents reuse as normal scene data. Change that suffix when generation changes.

This is an experiment for visual iteration, not completion of SpeedTree parity.

The preview bounds are fitted to 90% BNAM height and 42% BNAM width radius;
these are presentation limits, not a verified source-unit conversion.
