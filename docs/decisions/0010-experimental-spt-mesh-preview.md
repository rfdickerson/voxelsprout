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
foliage distribution are not original-game behavior. Tangents/weights are not evaluated. Profile control polygons are sampled
linearly for preview curvature and taper, not as original Bezier curves. Existing approximate leaf atlas/material treatment
and distant billboards remain. All limitations are logged on mesh import.

At most 64 branches with four six-sided segments each and 384 three-card leaf
clusters are emitted: 3072 wood and 2304 leaf triangles, excluding distant LODs.
Unsupported structure/splines fail explicitly; the preview does not silently
fall back to a compatible geometry claim. Generated preview geometry contributes
no gameplay collision. A dedicated -spt-mesh-preview-v5 cell-cache namespace
prevents reuse as normal scene data. Change that suffix when generation changes.

This is an experiment for visual iteration, not completion of SpeedTree parity.

The preview bounds are fitted to 90% BNAM height and 42% BNAM width radius;
these are presentation limits, not a verified source-unit conversion.


Curvature/foliage revision: disturbance control-point ordinates and its retained
third header value modulate deterministic lateral bow; gravity header values
provide a bounded downward bend. Radius-profile ordinates control taper.
Children attach to the sampled parent path, and branch slots are distributed
across parents before adding another sibling. These mappings remain explicit
experimental policies. Header interpretations, units and runtime evaluation are
not independently verified.

Foliage uses decoded 4005 map dimensions, with presentation clamps relative to
BNAM height, and separates leaf frequency from the eight-child branch cap.
A zero leaf frequency emits no leaf clusters. Positive frequencies determine a
bounded cluster count; clusters span outer branch paths, with trunk foliage
restricted to its upper section. Each cluster retains the 4005 source offset.
Leaf-map origins, atlas mapping and true leaf placement remain unverified.
