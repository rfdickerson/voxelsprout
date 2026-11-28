#!/usr/bin/env python3
"""Generate an explicitly selected, local-only TES4 repair overlay.

Requires a production audit for block boundaries and verifies its source hashes.
Never edits the installation. Reconstructed UVs and texture aliases require
visual review; they are not claimed to be the original author's coordinates.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib


def canonical(path):
    return path.replace('/', '\\').lower()


def fingerprint(data):
    value = 1469598103934665603
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return f'{value:016x}'


def archive_entries(path):
    with path.open('rb') as stream:
        magic, version, offset, flags, folders, files, folder_bytes, name_bytes, _ = struct.unpack('<9I', stream.read(36))
        if magic != 0x00415342 or version != 103:
            raise ValueError('repair reader requires named TES4 BSA v103')
        if flags & 3 != 3:
            raise ValueError('BSA lacks path names')
        stream.seek(offset)
        table = [struct.unpack('<QII', stream.read(16)) for _ in range(folders)]
        records = []
        for _, count, location in table:
            stream.seek(location - name_bytes)
            size = stream.read(1)[0]
            folder = stream.read(size).rstrip(b'\0').decode('ascii')
            records.extend((folder, struct.unpack('<QII', stream.read(16))) for _ in range(count))
        stream.seek(offset + folders * 16 + folder_bytes + folders + files * 16)
        names = stream.read(name_bytes).split(b'\0')
        return {canonical(folder + '\\' + name.decode('ascii')): (size, location, flags)
                for (folder, (_, size, location)), name in zip(records, names)}


def extract(path, entry):
    size, offset, flags = entry
    with path.open('rb') as stream:
        stream.seek(offset)
        data = stream.read(size & 0x3fffffff)
    if bool(flags & 4) != bool(size & 0x40000000):
        expected, = struct.unpack_from('<I', data)
        data = zlib.decompress(data[4:])
        if len(data) != expected:
            raise ValueError('BSA decoded length mismatch')
    return data


def block_offsets(data, asset):
    position = data.index(b'\n') + 1
    def read(fmt):
        nonlocal position
        result = struct.unpack_from('<' + fmt, data, position)
        position += struct.calcsize('<' + fmt)
        return result
    version, = read('I')
    if version >= 0x14000004:
        if read('B') != (1,):
            raise ValueError('unsupported endian')
    user, count = read('II')
    if user >= 3:
        read('I')
        for _ in range(3):
            length, = read('B')
            position += length
    types, = read('H')
    for _ in range(types):
        length, = read('I')
        position += length
    position += count * 2
    groups, = read('I')
    position += groups * 4
    if count != len(asset['blocks']) or version != asset['nifVersion']:
        raise ValueError('audit/header mismatch')
    offsets = []
    for kind, size in zip(asset['blocks'], asset['blockSizes']):
        if 0x0a010000 <= version < 0x0a020000 and not kind.startswith('bhk'):
            position += 4
        offsets.append(position)
        position += size
    return offsets


def reconstruct_uvs(positions, uvs, triangles):
    """Keep finite pairs exact; recover undefined pairs from nearby authored UVs.

    Prefer identical-position samples when their UVs agree. Otherwise use
    inverse-distance weights over finite edge neighbours, then the three nearest
    finite vertices for isolated defective components. No blanket UV clamping.
    """
    valid = [i for i, pair in enumerate(uvs) if all(math.isfinite(v) for v in pair)]
    valid_set = set(valid)
    invalid = [i for i in range(len(uvs)) if i not in valid_set]
    if invalid and not valid:
        raise ValueError('no finite authored UVs available for reconstruction')
    result = list(uvs)
    changes = []
    for vertex in invalid:
        same = [i for i in valid if positions[i] == positions[vertex]]
        if same and len({uvs[i] for i in same}) == 1:
            sources, method = same[:1], 'identical-position'
        else:
            neighbours = {i for tri in triangles if vertex in tri for i in tri}
            sources = sorted(neighbours.intersection(valid))
            method = 'finite-edge-neighbours'
            if not sources:
                sources = sorted(valid, key=lambda i: (math.dist(positions[i], positions[vertex]), i))[:3]
                method = 'nearest-finite-vertices'
        weights = [1 / max(math.dist(positions[i], positions[vertex]), 1e-6) for i in sources]
        result[vertex] = tuple(sum(uvs[i][axis] * weight for i, weight in zip(sources, weights)) / sum(weights)
                               for axis in range(2))
        changes.append({'vertex': vertex, 'method': method, 'sources': sources, 'replacement': result[vertex]})
    return result, changes


def repair_nif(data, asset):
    repaired = bytearray(data)
    changes = []
    for index, start in enumerate(block_offsets(data, asset)):
        if asset['blocks'][index] not in ('NiTriShapeData', 'NiTriStripsData'):
            continue
        position = start
        def read(fmt):
            nonlocal position
            values = struct.unpack_from('<' + fmt, data, position)
            position += struct.calcsize('<' + fmt)
            return values
        if asset['nifVersion'] >= 0x0a010072:
            read('I')
        count, = read('H')
        position += 2
        has_positions, = read('B')
        if not has_positions:
            continue
        positions = [read('3f') for _ in range(count)]
        flags, normals = read('HB')
        if normals:
            position += count * 12 * (3 if flags & 0x1000 else 1)
        position += 16
        colors, = read('B')
        if colors:
            position += count * 16
        uv_offset = position
        sets = [[read('2f') for _ in range(count)] for _ in range(flags & 63)]
        read('H')
        if asset['nifVersion'] >= 0x14000004:
            read('i')
        triangle_count, = read('H')
        triangles = []
        if asset['blocks'][index] == 'NiTriShapeData':
            read('I')
            if read('B')[0]:
                triangles = [read('3H') for _ in range(triangle_count)]
        else:
            strips, = read('H')
            lengths = [read('H')[0] for _ in range(strips)]
            if read('B')[0]:
                for length in lengths:
                    strip = read(f'{length}H')
                    triangles.extend(tuple(strip[t:t+3]) for t in range(length-2))
        for uv_set, uvs in enumerate(sets):
            values, edits = reconstruct_uvs(positions, uvs, triangles)
            for edit in edits:
                struct.pack_into('<2f', repaired, uv_offset + uv_set * count * 8 + edit['vertex'] * 8,
                                 *values[edit['vertex']])
                changes.append({'block': index, 'uv_set': uv_set, **edit})
    return bytes(repaired), changes


def safe_target(root, virtual):
    parts = canonical(virtual).split('\\')
    if any(part in ('', '.', '..') or ':' in part for part in parts):
        raise ValueError('unsafe overlay path')
    return root.joinpath(*parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--texture-alias', action='append', default=[], metavar='MISSING=SOURCE')
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())
    audit = json.loads(args.audit.read_text())
    base = args.profile.resolve().parent
    def absolute(path):
        path = Path(path)
        return str((path if path.is_absolute() else base / path).resolve())
    profile['data_root'] = absolute(profile['data_root'])
    for archive in profile['archives']:
        archive['path'] = absolute(archive['path'])
    for layer in profile.get('layers', []):
        layer['path'] = absolute(layer['path'])
    root = args.output.resolve()
    overlay = root / 'overlay'
    archives = {Path(a['path']).name: Path(a['path']) for a in profile['archives']}
    indexes = {name: archive_entries(path) for name, path in archives.items()}
    manifest = {'version': 1, 'source_profile': str(args.profile.resolve()),
                'source_audit_sha256': hashlib.sha256(args.audit.read_bytes()).hexdigest(),
                'visual_status': 'Unverified: local reconstructions, not original authored assets', 'repairs': []}
    for asset in audit['assets']:
        if not any(uv['nonfiniteVertices'] for uv in asset.get('uv', [])):
            continue
        path = asset['path']
        archive = archives[asset['archive']]
        data = extract(archive, indexes[asset['archive']][canonical(path)])
        if fingerprint(data) != asset['fingerprint']:
            raise ValueError('audit source fingerprint mismatch: ' + path)
        result, edits = repair_nif(data, asset)
        target = safe_target(overlay, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(result)
        manifest['repairs'].append({'path': path, 'source_sha256': hashlib.sha256(data).hexdigest(),
                                    'output_sha256': hashlib.sha256(result).hexdigest(), 'uv_edits': edits})
    for alias in args.texture_alias:
        target_path, source_path = alias.split('=', 1)
        source_path = canonical(source_path)
        matches = [(name, entries[source_path]) for name, entries in indexes.items() if source_path in entries]
        if not matches:
            raise ValueError('texture alias source absent: ' + source_path)
        name, entry = matches[-1]
        data = extract(archives[name], entry)
        target = safe_target(overlay, target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        manifest['repairs'].append({'path': target_path, 'method': 'explicit-authored-texture-alias',
                                    'source_path': source_path, 'source_archive': name,
                                    'output_sha256': hashlib.sha256(data).hexdigest()})
    profile.setdefault('layers', []).append({'id': 'local-tes4-repairs', 'name': 'Local TES4 asset repairs',
                                            'path': str(overlay), 'enabled': True})
    root.mkdir(parents=True, exist_ok=True)
    (root / 'profile.json').write_text(json.dumps(profile, indent=2) + '\n')
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f"Wrote {len(manifest['repairs'])} local repairs to {root}")


if __name__ == '__main__':
    main()
