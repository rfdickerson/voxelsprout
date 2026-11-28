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
header midpoints for root scale/radius, sampled control polygons for child
length/angle, parent placement windows and capped frequency. These are experimental policies, not verified spline evaluation:
RNG, scaling, angle conventions, last-level leaf assumption, topology, taper and
foliage distribution are not original-game behavior. Tangents/weights are not evaluated. Profile control polygons are sampled
linearly for preview curvature and taper, not as original Bezier curves. Existing approximate leaf atlas/material treatment
and distant billboards remain. All limitations are logged on mesh import.

At most 64 branches with four six-sided segments each and 384 three-card leaf
clusters are emitted: 3072 wood and 2304 leaf triangles, excluding distant LODs.
Unsupported structure/splines fail explicitly; the preview does not silently
fall back to a compatible geometry claim. Generated preview geometry contributes
no gameplay collision. A dedicated -spt-mesh-preview-v11 cell-cache namespace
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

Upper-canopy visual revision (2026-11-28): normalize root and child lengths
against the larger of the first two decoded level lengths. Child length uses
its header endpoints interpolated by the linearly sampled length control
polygon at attachment position. Remove the additional per-depth shortening.
Distribute each parent's bounded child quota across its entire placement window,
with seeded golden-angle azimuth spacing; orient children in the sampled parent
tangent frame. These are explicitly experimental generation choices, not verified
SpeedTree semantics. Source offsets, default rendering, and geometry caps remain
unchanged. Cache v8 separates this result from earlier visual iterations.

The first woody child level can use up to 16 attachments (later levels up to
eight), still sharing the overall 64-branch budget, to reduce large gaps along
the leader without increasing triangle limits.

Profile-driven canopy revision (2026-11-28, cache v9): sample the retained 6007
angle control polygon at attachment position instead of using one midpoint per
level. The bounded header remapping now uses a double intermediate and clamps
its result, preserving the input range before applying presentation limits.
Sample 6001 gravity along the path and 6000 disturbance for lateral bend and
heading change. Non-root paths retain bend at the tip instead of returning to a
straight endpoint. These choices still do not evaluate source Bezier tangents or
weights, or reproduce original angle conventions.

Leaf coverage is allocated by curved path length, decoded placement windows,
map height and capped frequency. The cumulative integer allocation preserves the
384-cluster budget without truncating the final branches. Nonterminal branches
use their outer placement window; the main trunk receives no clusters when it
has supporting branches. The assumed final leaf level's decoded 6004 profile
controls a bounded twig envelope around each attachment. Existing 4005 map
provenance, source level offsets, leaf-card dimensions and atlas approximation
are retained. Geometry budgets and compatibility status are unchanged.

Leaf-spray visual revision (2026-11-28, cache v11): carry each cluster's sampled
parent tangent, bounded twig spread and source leaf-level offset into the legacy
scene conversion. Distribute the same three cards around that local frame with
small seeded size/orientation variation instead of intersecting them at one
point. The twig spread is derived from the decoded final-level length profile;
map dimensions and map provenance remain intact. The fan, variance and atlas
selection are explicitly approximate. No new triangles are introduced.

Reserve the remaining branch budget across all remaining decoded woody levels.
The loaded TreeEnglishOakForest01SU has five levels; the prior budget could
consume all 64 branches before generating its terminal woody level. The new
allocation reaches that level while retaining the global cap. This is a preview
topology improvement, not proof of original SpeedTree branching semantics.
