# Anvil rowboat water-level check

2026-11-28: read-only inspection of local user-provided Oblivion.esm and
Architecture/Ships/RowBoat01.NIF with odai_bethesda_probe.

The harbor rowboat is STAT base 0x9493d, placed reference 0x9493e, exterior
Tamriel cell (-47,-9). Its engine position is (-191918,19.5421,34592.1),
scale 1, with only an authored vertical-axis rotation. The cell has no XCLW;
the current Oblivion importer uses sea level 0 in this case. Its generated water
contains 31 terrain-clipped patches. The water guard uses the same cell-water
builder rather than overriding its height. No rowboat mesh or plugin override
was found in the local repair overlay.

Parsed source mesh vertical bounds extend to -57.9711 beneath its origin
(source NIF Z maps to engine Y). Adding placement height gives approximately
-38.429: the lowest rendered geometry should lie below water level 0, while
the origin is above it. Thus the imported placement does not describe a boat
entirely suspended above the surface.

This supports keeping the source water level unchanged. It does not prove
pixel-correct waterline composition. Refraction, coverage, surface opacity and
contact cues remain candidates for the apparent separation in the screenshot;
no adjustment to boat placement or world water heights was made.

Reproduction: use the local Data directory with --modelrefs Oblivion.esm rowboat,
--nif Architecture/Ships/RowBoat01.NIF, and --buildcell Oblivion.esm Tamriel -47 -9.
No proprietary asset bytes are redistributed with this note.
