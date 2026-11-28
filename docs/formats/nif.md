# Minimal NIF mesh conversion

M3 now accepts one deliberately small **Morrowind 4.0.0.2** static geometry
subset. Oblivion and Skyrim mesh profiles return unsupported-version errors;
sharing block names is not evidence that their layouts or semantics match.
No retail asset compatibility has been established.

```sh
./build-aether-debug/aether convert mesh --profile morrowind triangle.nif
```

The CLI converts into an owned neutral mesh in memory and prints counts, source
label/name, block identities and offsets. It does not emit a cooked file, render,
load materials or assemble a scene. Exit codes follow the asset tools: 0 success,
2 bad arguments, 3 I/O failure, 4 unsupported/malformed/resource failure.

## Supported contract

- Exact text header `NetImmerse File Format, Version 4.0.0.2` with LF, matching
  little-endian binary version. Exactly two typed blocks, in either order:
  one NiTriShape and one NiTriShapeData. One footer root must identify the shape;
  its data link must identify the data block. No trailing bytes.
- Shape flags exactly 14, identity translation/rotation/scale and zero velocity.
  Null extra-data/controller/skin links, no properties, no bounding-volume object.
  Unsupported links and properties fail; they are never silently dropped.
- Nonempty positions and triangle lists. Optional normals and zero or one UV set.
  Vertex colors and match groups are unsupported. UV presence/count must agree.
  All float components must be finite, and the declared sphere radius nonnegative.
  Normals are not normalized or synthesized; missing arrays remain absent.
- Triangle-point count must equal three times the triangle count. Every index
  must address a source vertex. Degenerate triangles remain in source order.
  The converter widens indices to uint32 without changing topology or winding.

Names are length-prefixed printable ASCII, allowing an empty shape name, with a
1024-byte limit. Defaults cap input at 64 MiB and vertices/triangles at 65535 each.
Wire counts remain ushort-bounded even if caller limits are higher. Arrays are
checked against remaining bytes before allocation; failures carry absolute file
offsets. File input is borrowed only for the call. Allocation failures become
structured resource errors. This parser allocates owned wire values; it is not
an allocation-free envelope inspector.

## Neutral output and provenance

`scene::Mesh` owns positions, optional normals/UVs and uint32 indices. It contains
no NIF, Bethesda or Vulkan types. Source coordinates and units, UV orientation,
attribute order and winding are unchanged. The supported identity transform
means no matrix baking is necessary. No material/default shader is implied by
this geometry-only value, and success does not authorize a later renderer to
invent one.

`ConvertedMesh::provenance` owns the caller's source label (up to 4096 bytes),
original shape name, profile/version, original block indices and block/attribute
byte ranges. Block ranges include their type-name length and bytes. Absent arrays
have zero ranges. Vertex/triangle order gives a direct mapping back to the source
arrays. Declared bounds remain metadata, not trusted computed render bounds.
The input file is not retained or hashed; labels identify the caller-supplied
source, and ranges require the identical source bytes for later audit.

Moving the output or destroying input storage preserves all converted values.
Concurrent const readers are safe; mutation needs caller synchronization. Public
vectors are immutable by convention. Mesh and image headers compile using only
the scene include root. Format parsing remains in formats; assets moves arrays
and widens indices, with provenance kept separate from renderer-facing values.

## Explicit limits and next work

NiNode hierarchies, multiple shapes/roots, shared geometry, non-identity transforms,
properties/materials/textures, animation/controllers, extra-data, collision,
skinning, vertex colors, multiple UV sets, match groups, strips, later NIF versions
and non-ASCII names remain unsupported. This intentionally rejects most real game
meshes rather than reporting a partial conversion as complete. The next meaningful
extension needs its own supported-subset evidence and tests. Full M3 acceptance,
per-game materials, resolved asset lookup and scene assembly remain pending.

## Format evidence and licensing

Reviewed 2026-11-28:

- [Niftools nif.xml](https://raw.githubusercontent.com/niftools/nifxml/develop/nif.xml)
  supplies versioned layout facts for Header/Footer, NiObjectNET/NiAVObject,
  NiGeometryData and NiTriShapeData, including the older boolean width.
- OpenMW's [file reader](https://raw.githubusercontent.com/OpenMW/openmw/master/components/nif/niffile.cpp),
  [geometry data reader](https://raw.githubusercontent.com/OpenMW/openmw/master/components/nif/data.cpp),
  and [node reader](https://raw.githubusercontent.com/OpenMW/openmw/master/components/nif/node.cpp)
  were consulted to cross-check Morrowind framing and fields.

Niftools' repository [license](https://raw.githubusercontent.com/niftools/nifxml/develop/LICENSE)
is GPL-3.0; OpenMW has GPL repository constraints and file-specific notices.
No schema, generated parser, implementation, architecture, prose or binary fixture
was imported. The implementation and synthetic fixtures are independently authored;
there is no external code-adoption decision or new dependency. Any future copying
requires explicit license review and an ADR.

See [ADR 0007](../decisions/0007-minimal-nif-mesh.md), [ASSETS](../ASSETS.md), and
[M3 verification](../validation/AETHER-M3.md).
