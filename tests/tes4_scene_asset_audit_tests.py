#!/usr/bin/env python3
"""Production TES4 scene-audit checks using authored, game-data-free files."""
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
import importlib.util

spec = importlib.util.spec_from_file_location('tes4_asset_repairs',
    Path(__file__).resolve().parents[1] / 'scripts/tes4_asset_repairs.py')
repairs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repairs)

PROBE = str(Path(sys.argv.pop(1)).resolve())


def sub(tag, value):
    if isinstance(value, str):
        value = value.encode() + b'\0'
    return tag.encode() + struct.pack('<H', len(value)) + value


def record(tag, identity, *parts, flags=0, compressed=False):
    body = b''.join(parts)
    if compressed:
        flags |= 0x40000
        body = struct.pack('<I', len(body)) + zlib.compress(body)
    return tag.encode() + struct.pack('<4I', len(body), flags, identity, 0) + body


def group(label, kind, body):
    if isinstance(label, int):
        label = struct.pack('<I', label)
    if isinstance(label, str):
        label = label.encode()
    return b'GRUP' + struct.pack('<I4siHH', 20 + len(body), label, kind, 0, 0) + body


def plugin(model='synthetic.nif', master=None, deleted=False, compressed=False, enable_parent=None):
    header = [sub('HEDR', struct.pack('<fII', 1, 0, 1))]
    if master:
        header += [sub('MAST', master), sub('DATA', bytes(8))]
    stat = record('STAT', 0x100, sub('EDID', 'SyntheticStatic'), sub('MODL', model),
                  flags=0x20 if deleted else 0, compressed=compressed)
    cell = record('CELL', 0x200, sub('EDID', 'SyntheticCell'), sub('DATA', bytes(2)),
                  sub('XCLC', struct.pack('<ii', -48, -8)))
    parts = [sub('NAME', struct.pack('<I', 0x100)),
             sub('DATA', struct.pack('<6f', 1, 2, 3, 0, 0, 0))]
    if enable_parent:
        parts.append(sub('XESP', struct.pack('<II', 0x301, enable_parent == 'opposite')))
    reference = record('REFR', 0x300, *parts)
    if enable_parent:
        reference += record('REFR', 0x301, sub('NAME', struct.pack('<I', 0x100)),
                            sub('DATA', struct.pack('<6f', 1, 2, 3, 0, 0, 0)), flags=0x800)
    contents = group(bytes(4), 4, group(bytes(4), 5,
        cell + group(0x200, 6, group(0x200, 9, reference))))
    world = record('WRLD', 0x400, sub('EDID', 'SyntheticWorld'))
    return record('TES4', 0, *header) + group('STAT', 0, stat) + group('WRLD', 0,
        world + group(0x400, 1, contents))


def nif(version=0x14000004, controller=None, strips=False, textured=False,
        uv_sets=None, uv_set=0, uv_transform=None,
        stitched=False, stencil_mode=3, scale=1, bs_version=10, shape_name=''):
    # Authored geometry plus adjacent property/controller sentinels. Stream
    # framing and fields deliberately differ across the retail TES4 versions.
    names = ['NiStencilProperty', 'NiAlphaProperty', 'NiTriShape', 'NiTriShapeData']
    if strips:
        names[2:4] = ['NiTriStrips', 'NiTriStripsData']
    sized = lambda text: struct.pack('<I', len(text)) + text.encode()
    net = sized('') + struct.pack('<Ii', 0, -1)
    legacy = version <= 0x0a000102
    stencil = net + (bytes(2) if legacy else b'')
    stencil += struct.pack('<B7I', 0, 0, 0, 0xffffffff, 0, 0, 0, stencil_mode)
    alpha = net + struct.pack('<HB', 0x200, 128)
    av = sized(shape_name) + net[4:] + struct.pack('<H3f9ffI2ii', 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, scale, 2, 0, 1, -1)
    if textured:
        av = av[:-16] + struct.pack('<I4i', 3, 0, 1, 4, -1)
    shape = av + struct.pack('<iiB', 3, -1, 0)
    geometry = (bytes(4) if version >= 0x0a010072 else b'') + struct.pack('<H', 4)
    geometry += (bytes(2) if version >= 0x0a010000 else b'') + bytes([1])
    geometry += struct.pack('<12f', 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1)
    if uv_sets is None:
        uv_sets = [[0, 0, 1, 0, 0, 1, 1, 1]] if textured else []
    geometry += struct.pack('<HB4fB', len(uv_sets), 0, 0, 0, 0, 1, 0)
    for values in uv_sets:
        geometry += struct.pack('<8f', *values)
    geometry += bytes(2)
    geometry += (struct.pack('<i', -1) if version >= 0x14000004 else b'')
    if strips:
        geometry += (struct.pack('<3H', 2, 1, 6) if stitched else
                     struct.pack('<4H', 2, 2, 3, 3))
        geometry += bytes([1]) if version >= 0x0a000103 else b''
        geometry += (struct.pack('<6H', 0, 1, 2, 2, 3, 1) if stitched else
                     struct.pack('<6H', 0, 1, 2, 0, 3, 1))
    else:
        geometry += struct.pack('<HI', 2, 6) + (bytes([1]) if version >= 0x0a010000 else b'')
        geometry += struct.pack('<6HH', 0, 1, 2, 0, 3, 1, 0)
    blocks = [stencil, alpha, shape, geometry]
    if textured:
        names += ['NiTexturingProperty', 'NiSourceTexture']
        prop = net + (bytes(2) if legacy else b'') + struct.pack('<II', 2, 7)
        prop += bytes([1]) + struct.pack('<4I', 5, 3, 2, uv_set)
        prop += bytes(4) if version <= 0x0a040001 else b''
        if version >= 0x0a010000:
            prop += bytes([uv_transform is not None])
            if uv_transform is not None:
                prop += struct.pack('<5fI2f', *uv_transform)
        prop += bytes(6) + bytes(4)  # absent remaining slots and no shader textures
        source = net + bytes([1]) + sized('textures/test.dds')
        source += struct.pack('<i', -1) if version >= 0x0a010000 else b''
        source += struct.pack('<3IB', 0, 0, 0, 1)
        source += bytes([1]) if version >= 0x0a010067 else b''
        blocks += [prop, source]
    if controller:
        names.append(controller)
        prefix = struct.pack('<iH4fi', -1, 0, 1, 0, 0, 1, -1)
        if 0x0a010068 <= version <= 0x0a01006c:
            prefix += bytes(1)
        if controller in ['NiAlphaController', 'NiTransformController']:
            blocks.append(prefix + struct.pack('<i', -1))
        elif controller in ['NiPSysModifierActiveCtlr', 'NiPSysEmitterSpeedCtlr',
                            'NiPSysEmitterLifeSpanCtlr', 'NiPSysEmitterInitialRadiusCtlr',
                            'NiPSysEmitterDeclinationCtlr', 'NiPSysEmitterDeclinationVarCtlr',
                            'NiPSysEmitterPlanarAngleCtlr', 'NiPSysEmitterPlanarAngleVarCtlr']:
            blocks.append(prefix + struct.pack('<i', -1) + sized('Emitter'))
        elif controller == 'NiBoolTimelineInterpolator':
            blocks.append(struct.pack('<Bi', 1, -1))
        elif controller == 'NiBooleanExtraData':
            blocks.append(sized('Flag') + bytes([1]))
        elif controller == 'NiFogProperty':
            blocks.append(net + bytes(18))
        elif controller in ['BSWindModifier', 'NiPSysColliderManager', 'BSParentVelocityModifier']:
            blocks.append(sized('Modifier') + struct.pack('<IiB', 0, -1, 1) + bytes(4))
        elif controller in ['NiPSysDragModifier', 'NiPSysBombModifier']:
            blocks.append(sized('Modifier') + struct.pack('<IiB', 0, -1, 1) +
                          bytes(28 if controller == 'NiPSysDragModifier' else 32))
        elif controller == 'BSPSysArrayEmitter':
            blocks.append(sized('Emitter') + struct.pack('<IiB', 0, -1, 1) + bytes(56) +
                          struct.pack('<i', -1))
        elif controller == 'NiPSysMeshUpdateModifier':
            blocks.append(sized('Modifier') + struct.pack('<IiB', 0, -1, 1) +
                          struct.pack('<I2i', 2, 2, 3))
        elif controller == 'bhkSimpleShapePhantom':
            blocks.append(bytes(100))
        elif controller in ['bhkPCollisionObject', 'bhkSPCollisionObject']:
            blocks.append(struct.pack('<iHi', -1, 1, -1))
        elif controller == 'NiPSysSphereEmitter':
            blocks.append(sized('Emitter') + struct.pack('<IiB', 0, -1, 1) + bytes(56) +
                          struct.pack('<if', -1, 2))
        elif controller in ['NiPSysSphericalCollider', 'NiPSysPlanarCollider']:
            blocks.append(bytes(26 if controller == 'NiPSysSphericalCollider' else 54))
        elif controller == 'NiPSysGravityStrengthCtlr':
            blocks.append(prefix + struct.pack('<i', -1) + sized('Gravity'))
        elif controller == 'NiSkinPartition':
            blocks.append(struct.pack('<I5HH3H6f3HB6B', 1, 3, 1, 1, 0, 2,
                0, 0, 1, 2, 1, 0, 1, 0, 1, 0, 0, 1, 2, 1, 0, 0, 0, 0, 0, 0))
        elif controller == 'NiMaterialColorController':
            blocks.append(prefix + (bytes(2) if version >= 0x0a010000 else b'') +
                          struct.pack('<i', -1))
        elif controller == 'BSKeyframeController':
            blocks.append(prefix + struct.pack('<2i', -1, -1))
        elif controller == 'NiSkinInstance':
            blocks.append(struct.pack('<2iI', -1, -1, 0))
        elif controller == 'NiSkinData':
            blocks.append(bytes(52) + struct.pack('<IiB', 0, -1, 1))
        elif controller == 'NiFlipController':
            blocks.append(prefix + bytes(12) + struct.pack('<I2i', 2, -1, -1))
        elif controller == 'NiControllerSequence':
            sequence = sized('Idle') + struct.pack('<II', 1, 1)
            if version <= 0x0a01006e:
                sequence += struct.pack('<iiiHB', -1, -1, -1, 0, 1)
                sequence += b''.join(sized(n) for n in ['Root', '', 'NiTransformController', '', ''])
            else:
                sequence += struct.pack('<iiBi5i', -1, -1, 1, -1, 0, 0, 0, 0, 0)
            sequence += struct.pack('<fiIf', 1, -1, 0, 1)
            sequence += (bytes(4) if version <= 0x0a040001 else b'')
            sequence += struct.pack('<2f', 0, 1)
            sequence += (bytes(1) if version == 0x0a01006a else b'')
            sequence += struct.pack('<i', -1) + sized('Root')
            sequence += (struct.pack('<i', -1) if version >= 0x0a010071 else b'')
            blocks.append(sequence)
        elif controller == 'NiBlendTransformInterpolator':
            if version < 0x0a010070:
                blocks.append(struct.pack('<HH', 1, 1) +
                              struct.pack('<iffif', -1, 1, 1, 0, 1) +
                              struct.pack('<BfBHHii', 1, 0, 0, 1, 0, 0, 0) + bytes(35))
            else:
                blocks.append(struct.pack('<BBf', 1, 2, 0))
        elif controller == 'NiCamera':
            blocks.append(av + bytes(59))
        elif controller == 'bhkMultiSphereShape':
            blocks.append(bytes((4 if legacy else 0) + 16) +
                          struct.pack('<I', 2) + bytes(32))
        elif controller == 'bhkMeshShape':
            blocks.append(bytes(36) + struct.pack('<I', 1) + bytes(12) + bytes(12) +
                          struct.pack('<Ii', 1, 3))
        elif controller == 'bhkConvexSweepShape':
            blocks.append(struct.pack('<i', 2) + (bytes(4) if legacy else b'') +
                          struct.pack('<I4f', 0, 0.1, 0, 0, 0))
        elif controller == 'bhkMoppBvTreeShape':
            blocks.append(struct.pack('<i', 2) + bytes(12) + struct.pack('<fI', 1, 16) +
                          (bytes(16) if version >= 0x0a010000 else b'') + bytes(16))
        elif controller in ['bhkBoxShape', 'bhkTransformShape']:
            blocks.append(bytes((32 if controller == 'bhkBoxShape' else 84) + (4 if legacy else 0)))
        elif controller == 'bhkRigidBody':
            blocks.append(bytes((204 if legacy else 228) + 8))
        elif controller == 'bhkNiTriStripsShape':
            blocks.append(bytes(32 + (4 if legacy else 0) + (16 if version >= 0x0a010000 else 0)) +
                          struct.pack('<IiII', 1, 3, 1, 0))
        elif controller == 'bhkListShape':
            blocks.append(struct.pack('<Ii', 1, 2) + bytes(28 + (4 if legacy else 0)) +
                          struct.pack('<II', 1, 0))
        elif controller == 'NiPSysMeshEmitter':
            blocks.append(sized('Emitter') + struct.pack('<IiB', 0, -1, 1) + bytes(56) +
                          struct.pack('<IiII3f', 1, 2, 0, 0, 1, 0, 0))
        else:
            raise ValueError(controller)
        names.append('NiAlphaProperty')
        blocks.append(alpha)
    parts = '.'.join(str((version >> shift) & 255) for shift in [24, 16, 8, 0])
    line = f'{"NetImmerse" if legacy else "Gamebryo"} File Format, Version {parts}\n'.encode()
    header = struct.pack('<I', version) + (bytes([1]) if version >= 0x14000003 else b'')
    header += (struct.pack('<I', 10) if version >= 0x0a000108 else b'')
    header += struct.pack('<I', len(blocks))
    header += (struct.pack('<I', bs_version) + bytes(3) if version >= 0x0a010000 or version == 0x0a000102 else b'')
    header += struct.pack('<H', len(names)) + b''.join(sized(n) for n in names)
    header += struct.pack('<' + 'H' * len(names), *range(len(names))) + bytes(4)
    separator = bytes(4) if 0x0a000000 <= version < 0x0a020000 else b''
    return line + header + b''.join((b'' if name.startswith('bhk') else separator) + block for name, block in zip(names, blocks)) + struct.pack('<Ii', 1, 2)


def dds():
    words = [124, 0x81007, 4, 4, 8, 0, 1] + [0] * 11
    words += [32, 4, int.from_bytes(b'DXT1', 'little'), 0, 0, 0, 0, 0]
    words += [0x1000, 0, 0, 0, 0]
    return b'DDS ' + struct.pack('<31I', *words) + bytes(8)


def bsa(contents):
    # v103 sets embed-names even though payloads have no embedded name.
    folder = b'meshes\0'
    name = b'synthetic.nif\0'
    start = 36 + 16
    data_offset = start + 1 + len(folder) + 16 + len(name)
    payload = struct.pack('<I', len(contents)) + zlib.compress(contents)
    return struct.pack('<4s8I', b'BSA\0', 103, 36, 0x107, 1, 1, len(folder), len(name), 1) + \
        struct.pack('<QII', 0, 1, start + len(name)) + bytes([len(folder)]) + folder + \
        struct.pack('<QII', 0, len(payload), data_offset) + name + payload


class AuditChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'Data'
        self.root.mkdir()
        self.report_path = Path(self.tmp.name) / 'report.json'
        (self.root / 'Base.esm').write_bytes(plugin())
        (self.root / 'Base.bsa').write_bytes(bsa(nif()))
        (self.root / 'textures').mkdir()
        (self.root / 'textures/test.dds').write_bytes(dds())
        self.profile = {'version': 1, 'name': 'Synthetic TES4', 'game': 'oblivion',
                        'data_root': str(self.root), 'plugins': ['Base.esm'],
                        'archives': [{'path': str(self.root / 'Base.bsa'), 'required': True}]}
        self.scope = {'version': 1, 'regions': [{'worldspace': 'SyntheticWorld',
                      'grid': [-48, -48, -8, -8]}], 'extra_assets': ['textures/test.dds']}

    def run_audit(self, success=True):
        for name, value in [('profile.json', self.profile), ('scope.json', self.scope)]:
            path = self.root / name
            text = json.dumps(value)
            if not path.exists() or path.read_text() != text:
                path.write_text(text)
        result = subprocess.run([PROBE, '--scene-asset-audit', str(self.root / 'profile.json'),
            str(self.root / 'scope.json'), str(self.report_path)], capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        report = self.report_path
        return json.loads(report.read_text()) if report.exists() else None

    def run_mesh_audit(self, success=True):
        (self.root / 'profile.json').write_text(json.dumps(self.profile))
        result = subprocess.run([PROBE, '--mesh-asset-audit', str(self.root / 'profile.json'),
            str(self.report_path)], capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return json.loads(self.report_path.read_text())

    def test_mesh_inventory_checks_unplaced_loose_assets(self):
        (self.root / 'meshes').mkdir()
        (self.root / 'meshes/unplaced.nif').write_bytes(b'corrupt')
        report = self.run_mesh_audit(False)
        self.assertEqual(report['summary']['nifs'], 2)
        self.assertTrue(any(i['path'] == 'meshes\\unplaced.nif' for i in report['issues']))

    def test_mesh_inventory_winner_and_stable_evidence(self):
        (self.root / 'meshes').mkdir()
        (self.root / 'meshes/synthetic.nif').write_bytes(nif(strips=True))
        report = self.run_mesh_audit()
        self.assertEqual(report, self.run_mesh_audit())
        self.assertEqual(report['summary']['nifs'], 1)
        asset = report['assets'][0]
        self.assertEqual(asset['archive'], '')
        self.assertTrue(asset['fingerprint'])
        self.assertEqual(asset['shapes'][0]['triangles'], 2)
        self.assertEqual(asset['shapes'][0]['rejectedTriangles'], 0)

    def test_strip_stitch_parity_and_authored_front_face(self):
        for mode, scale, expected in [
            (1, 1, [0, 1, 2, 2, 1, 3]),
            (2, 1, [0, 2, 1, 2, 3, 1]),
            (1, -1, [0, 2, 1, 2, 3, 1]),
            (2, -1, [0, 1, 2, 2, 1, 3])]:
            with self.subTest(stencil=mode, scale=scale):
                (self.root / 'Base.bsa').write_bytes(bsa(nif(strips=True, stitched=True,
                    stencil_mode=mode, scale=scale)))
                asset = self.run_mesh_audit()['assets'][0]
                self.assertEqual(asset['shapes'][0]['indexSample'], expected)
                self.assertFalse(asset['shapes'][0]['twoSided'])
                self.assertEqual(asset['mirroredShapes'], int(scale < 0))
                self.assertEqual(asset['clockwiseShapes'], int(mode == 2))

    def test_legacy_skin_and_controller_boundaries(self):
        for version, block in [(0x0a000102, 'NiSkinInstance'), (0x0a000102, 'NiSkinData'),
                               (0x0a000102, 'NiSkinPartition'), (0x0a010065, 'NiTransformController'),
                               (0x0a010065, 'NiMaterialColorController'), (0x0a000102, 'BSKeyframeController'),
                               (0x0a010065, 'NiFlipController'), (0x0a01006a, 'NiAlphaController')]:
            with self.subTest(version=hex(version), block=block):
                (self.root / 'Base.bsa').write_bytes(bsa(nif(version, controller=block)))
                asset = next(a for a in self.run_audit()['assets'] if a['path'].endswith('.nif'))
                self.assertEqual(asset['blocks'][-2:], [block, 'NiAlphaProperty'])

    def test_legacy_blend_and_mesh_shape_boundaries(self):
        for block in ['NiBlendTransformInterpolator', 'bhkMeshShape']:
            with self.subTest(block=block):
                version = 0x0a010065 if block == 'NiBlendTransformInterpolator' else 0x0a000100
                (self.root / 'Base.bsa').write_bytes(bsa(nif(version, controller=block)))
                report = self.run_audit()
                asset = next(a for a in report['assets'] if a['path'].endswith('.nif'))
                self.assertEqual(asset['blocks'][-2:], [block, 'NiAlphaProperty'])
                (self.root / 'Base.bsa').write_bytes(bsa(nif(version, controller=block)[:-25]))
                self.run_audit(False)

    def test_mesh_inventory_invalid_index_fails(self):
        mesh = nif().replace(struct.pack('<IB6HH', 6, 1, 0, 1, 2, 0, 3, 1, 0),
                             struct.pack('<IB6HH', 6, 1, 0, 1, 9, 0, 3, 1, 0))
        (self.root / 'Base.bsa').write_bytes(bsa(mesh))
        report = self.run_mesh_audit(False)
        self.assertTrue(any(i['kind'] == 'partial_geometry' for i in report['issues']))

    def test_production_tes4_archive_nif_dds_and_determinism(self):
        report = self.run_audit()
        self.assertEqual(report, self.run_audit())
        self.assertEqual(report['summary']['cells'], 1)
        self.assertEqual(report['cells'][0]['references'][0]['position'], [1, 2, 3])
        model = next(a for a in report['assets'] if a['path'].endswith('.nif'))
        self.assertEqual(model['nifVersion'], 0x14000004)
        self.assertEqual(model['blocks'], ['NiStencilProperty', 'NiAlphaProperty', 'NiTriShape', 'NiTriShapeData'])
        self.assertEqual(model['archive'], 'Base.bsa')
        self.assertTrue(model['parsed'])
        self.assertEqual(model['blockSizes'][:2], [41, 15])
        self.assertEqual(model['geometry']['shapes'], 1)
        self.assertEqual(report['cells'][0]['assembly']['instances'], 1)
        texture = next(a for a in report['assets'] if a['path'].endswith('.dds'))
        self.assertEqual(texture['texture']['width'], 4)
        self.assertEqual(texture['texture']['decodedBytes'], 8)

    def test_missing_dependency_is_nonzero_with_report(self):
        self.scope['extra_assets'].append('textures/absent.dds')
        report = self.run_audit(False)
        self.assertFalse(report['passed'])
        self.assertTrue(any(i['kind'] == 'missing_asset' for i in report['issues']))

    def test_malformed_dds(self):
        (self.root / 'textures/test.dds').write_bytes(dds()[:-1])
        report = self.run_audit(False)
        self.assertTrue(any(i['kind'] == 'asset_parse' and i['identity'].endswith('.dds')
                            for i in report['issues']))

    def test_assembly_texture_failure_names_dependency(self):
        (self.root / 'Base.bsa').write_bytes(bsa(nif(textured=True)))
        (self.root / 'textures/test.dds').write_bytes(dds()[:-1])
        report = self.run_audit(False)
        assembly = report['cells'][0]['assembly']
        self.assertTrue(assembly['textureFailures'])
        self.assertTrue(any(path.replace('/', '\\').lower().endswith('test.dds')
                            and reason for path, reason in assembly['textureFailures'].items()))
        self.assertEqual(assembly['failedModels'], [])

    def test_malformed_unsized_nif(self):
        (self.root / 'Base.bsa').write_bytes(bsa(nif()[:100]))
        report = self.run_audit(False)
        self.assertTrue(any(i['kind'] == 'asset_parse' for i in report['issues']))
        failures = report['cells'][0]['assembly']['failedModels']
        self.assertEqual(len(failures), 1)
        self.assertTrue(failures[0]['path'].lower().endswith('synthetic.nif'))
        self.assertEqual(failures[0]['reason'], 'mesh_unreadable')
        self.assertTrue(failures[0]['baseFormId'])

    def test_authored_editor_geometry_is_excluded_without_assembly_failure(self):
        (self.root / 'Base.bsa').write_bytes(bsa(nif(shape_name='EditorMarker')))
        report = self.run_audit()
        assembly = report['cells'][0]['assembly']
        self.assertEqual(assembly['instances'], 0)
        self.assertEqual(assembly['unreadableMeshes'], 0)
        self.assertEqual(assembly['nonrenderingModels'][0]['reason'], 'authored editor-marker geometry')
        model = next(a for a in report['assets'] if a['path'].endswith('.nif'))
        self.assertEqual(model['geometry']['editorMarkerSubtrees'], 1)

    def test_assembly_resolves_enable_parent_and_opposite_state(self):
        for mode, instances, disabled in [('normal', 0, True), ('opposite', 1, False)]:
            with self.subTest(mode=mode):
                (self.root / 'Base.esm').write_bytes(plugin(enable_parent=mode))
                report = self.run_audit()
                self.assertEqual(report['cells'][0]['assembly']['instances'], instances)
                child = next(r for r in report['cells'][0]['references'] if r['formId'] == 0x300)
                self.assertEqual(child['disabled'], disabled)
                self.assertEqual(child['enableParent'], 0x301)
                self.assertTrue(any(e.get('reference') == 0x301 and 'initially disabled' in e['reason']
                                    for e in report['exclusions']))

    def test_loose_override_and_tes4_version5(self):
        (self.root / 'meshes').mkdir()
        (self.root / 'meshes/synthetic.nif').write_bytes(nif(0x14000005))
        report = self.run_audit()
        model = next(a for a in report['assets'] if a['path'].endswith('.nif'))
        self.assertEqual(model['archive'], '')
        self.assertEqual(model['nifVersion'], 0x14000005)

    def test_compressed_tes4_record(self):
        (self.root / 'Base.esm').write_bytes(plugin(compressed=True))
        report = self.run_audit()
        self.assertEqual(report['cells'][0]['assembly']['instances'], 1)

    def test_nonfinite_geometry_is_rejected(self):
        mesh = nif().replace(struct.pack('<12f', 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1),
                             struct.pack('<12f', 0, 0, 0, float('nan'), 0, 0, 0, 1, 0, 0, 0, 1))
        (self.root / 'Base.bsa').write_bytes(bsa(mesh))
        report = self.run_audit(False)
        self.assertTrue(any(i['kind'] == 'nonfinite_geometry' for i in report['issues']))

    def test_out_of_range_triangle_is_rejected(self):
        mesh = nif().replace(struct.pack('<IB6HH', 6, 1, 0, 1, 2, 0, 3, 1, 0),
                             struct.pack('<IB6HH', 6, 1, 0, 1, 9, 0, 3, 1, 0))
        (self.root / 'Base.bsa').write_bytes(bsa(mesh))
        report = self.run_audit(False)
        self.assertTrue(any(i['kind'] == 'partial_mesh_parse' for i in report['issues']))

    def test_empty_scope_cannot_pass(self):
        self.scope['regions'][0]['worldspace'] = 'DoesNotExist'
        report = self.run_audit(False)
        self.assertTrue(any(i['kind'] == 'empty_region' for i in report['issues']))

    def test_unknown_contract_field_rejected(self):
        self.scope['regionz'] = []
        self.assertIsNone(self.run_audit(False))

    def test_reversed_bounds_rejected(self):
        self.scope['regions'][0]['grid'] = [5, 4, 0, 0]
        self.assertIsNone(self.run_audit(False))

    def test_early_tes4_versions(self):
        for version in [0x0a000100, 0x0a000102, 0x0a01006a, 0x0a020000]:
            with self.subTest(version=hex(version)):
                (self.root / 'Base.bsa').write_bytes(bsa(nif(version)))
                self.assertEqual(self.run_audit()['cells'][0]['assembly']['instances'], 1)

    def test_early_tes4_strips_and_texture_layouts(self):
        for version in [0x0a000100, 0x0a000102, 0x0a01006a, 0x0a020000, 0x14000004]:
            with self.subTest(version=hex(version)):
                (self.root / 'Base.bsa').write_bytes(bsa(nif(version, strips=True, textured=True)))
                report = self.run_audit()
                self.assertEqual(report['cells'][0]['assembly']['instances'], 1)
                texture = next(a for a in report['assets'] if a['path'].endswith('.dds'))
                self.assertIn('meshes\\synthetic.nif', texture['parents'])

    def test_bad_early_record_separator_rejected(self):
        mesh = nif(0x0a01006a)
        payload = bytes(4) + struct.pack('<Ii', 0, -1) + struct.pack('<B7I', 0, 0, 0, 0xffffffff, 0, 0, 0, 3)
        offset = mesh.index(payload) - 4
        mesh = mesh[:offset] + struct.pack('<I', 1) + mesh[offset + 4:]
        (self.root / 'Base.bsa').write_bytes(bsa(mesh))
        report = self.run_audit(False)
        self.assertTrue(any(i['kind'] == 'asset_parse' and 'separator' in i['diagnostic']
                            for i in report['issues']))

    def test_additional_tes4_effect_block_boundaries(self):
        for block in ['NiPSysModifierActiveCtlr', 'NiPSysEmitterSpeedCtlr',
                      'NiPSysEmitterLifeSpanCtlr', 'NiPSysEmitterInitialRadiusCtlr',
                      'NiBoolTimelineInterpolator', 'NiBooleanExtraData', 'NiFogProperty',
                      'BSWindModifier', 'NiPSysColliderManager', 'NiPSysSphereEmitter',
                      'NiPSysSphericalCollider', 'NiPSysPlanarCollider', 'BSParentVelocityModifier',
                      'NiPSysDragModifier', 'NiPSysBombModifier', 'BSPSysArrayEmitter',
                      'NiPSysEmitterDeclinationCtlr', 'NiPSysEmitterDeclinationVarCtlr',
                      'NiPSysEmitterPlanarAngleCtlr', 'NiPSysEmitterPlanarAngleVarCtlr',
                      'NiCamera', 'bhkMultiSphereShape', 'NiPSysMeshUpdateModifier',
                      'bhkSimpleShapePhantom', 'bhkPCollisionObject', 'bhkSPCollisionObject']:
            with self.subTest(block=block):
                (self.root / 'Base.bsa').write_bytes(bsa(nif(controller=block)))
                report = self.run_audit()
                model = next(a for a in report['assets'] if a['path'].endswith('.nif'))
                self.assertEqual(model['blocks'][-2:], [block, 'NiAlphaProperty'])

    def test_tes4_controller_boundaries(self):
        for version, controller in [(0x0a020000, 'NiControllerSequence'),
                (0x14000004, 'NiControllerSequence'), (0x0a01006a, 'NiControllerSequence'),
                (0x0a020000, 'NiBlendTransformInterpolator'),
                (0x0a000100, 'bhkConvexSweepShape'), (0x14000004, 'NiPSysMeshEmitter'),
                (0x0a020000, 'NiAlphaController'), (0x14000004, 'NiPSysGravityStrengthCtlr')]:
            with self.subTest(version=hex(version), controller=controller):
                (self.root / 'Base.bsa').write_bytes(bsa(nif(version, controller)))
                report = self.run_audit()
                model = next(a for a in report['assets'] if a['path'].endswith('.nif'))
                self.assertEqual(model['blocks'][-2:], [controller, 'NiAlphaProperty'])
                self.assertEqual(model['blockSizes'][-1], 15)

    def test_legacy_havok_bounds(self):
        for version in [0x0a000100, 0x0a000102, 0x0a020000, 0x14000004]:
            for block in ['bhkMoppBvTreeShape', 'bhkBoxShape', 'bhkTransformShape',
                          'bhkRigidBody', 'bhkNiTriStripsShape', 'bhkListShape']:
                with self.subTest(version=hex(version), block=block):
                    (self.root / 'Base.bsa').write_bytes(bsa(nif(version, block)))
                    report = self.run_audit()
                    model = next(a for a in report['assets'] if a['path'].endswith('.nif'))
                    self.assertEqual(model['blocks'][-2:], [block, 'NiAlphaProperty'])
                    self.assertEqual(model['blockSizes'][-1], 15)

    def test_truncated_new_block_layouts_rejected(self):
        for version, block in [(0x0a01006a, 'NiControllerSequence'),
                (0x0a020000, 'NiBlendTransformInterpolator'), (0x0a020000, 'NiAlphaController'),
                (0x14000004, 'NiPSysGravityStrengthCtlr'), (0x14000004, 'NiPSysMeshEmitter'),
                (0x0a000100, 'bhkConvexSweepShape'), (0x0a000102, 'bhkMoppBvTreeShape'),
                (0x0a000102, 'bhkRigidBody')]:
            with self.subTest(version=hex(version), block=block):
                (self.root / 'Base.bsa').write_bytes(bsa(nif(version, block)[:-24]))
                report = self.run_audit(False)
                self.assertTrue(any(i['kind'] == 'asset_parse' for i in report['issues']))

    @staticmethod
    def uv_hash(values):
        result = 14695981039346656037
        for value in struct.pack('<' + 'f' * len(values), *values):
            result = ((result ^ value) * 1099511628211) & ((1 << 64) - 1)
        return result

    def uv_result(self):
        report = self.run_audit()
        model = next(a for a in report['assets'] if a['path'].endswith('.nif'))
        return model['uv'][0]

    def test_uv_sets_preserve_orientation_and_tiling(self):
        first = [0, 0, 1, 0, 0, 1, 1, 1]
        second = [-2, 0.25, 4, 0.25, -2, 1.25, 4, 1.25]
        for version in [0x0a000100, 0x0a000102, 0x0a01006a, 0x0a020000, 0x14000004, 0x14000005]:
            for selected, values in enumerate([first, second]):
                with self.subTest(version=hex(version), selected=selected):
                    (self.root / 'Base.bsa').write_bytes(bsa(nif(version, textured=True,
                        uv_sets=[first, second], uv_set=selected)))
                    uv = self.uv_result()
                    self.assertEqual(uv['selectedSet'], selected)
                    self.assertEqual(uv['uvVertices'], 4)
                    self.assertEqual(uv['fingerprint'], self.uv_hash(values))
                    self.assertEqual(uv['referencedMin'], [min(values[0::2]), min(values[1::2])])
                    self.assertEqual(uv['referencedMax'], [max(values[0::2]), max(values[1::2])])

    def test_uv_max_transform_rotates_about_center(self):
        (self.root / 'Base.bsa').write_bytes(bsa(nif(textured=True,
            uv_transform=[0, 0, 1, 1, math.pi, 1, 0.5, 0.5])))
        uv = self.uv_result()
        for actual, expected in zip(uv['referencedMin'] + uv['referencedMax'], [0, 0, 1, 1]):
            self.assertAlmostEqual(actual, expected, places=6)
        for actual, expected in zip(uv['sample'], [1, 1, 0, 1, 1, 0, 0, 0]):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_uv_transform_order_and_maya_v_axis(self):
        for method, expected in [
                (0, [0.75, 0.5, 2.75, 0.5, 0.75, 3.5, 2.75, 3.5]),
                (1, [1.0, 0.5, 3.0, 0.5, 1.0, 3.5, 3.0, 3.5]),
                (2, [0.75, 0.5, 2.75, 0.5, 0.75, -2.5, 2.75, -2.5])]:
            with self.subTest(method=method):
                (self.root / 'Base.bsa').write_bytes(bsa(nif(textured=True,
                    uv_transform=[0.75, 0.5, 2, 3, 0, method, 0.5, 0.5])))
                uv = self.uv_result()
                for actual, value in zip(uv['sample'], expected):
                    self.assertAlmostEqual(actual, value, places=6)

    def test_missing_authored_uv_set_fails(self):
        (self.root / 'Base.bsa').write_bytes(bsa(nif(textured=True, uv_set=2)))
        report = self.run_audit(False)
        self.assertTrue(any(i['kind'] == 'uv_cardinality' for i in report['issues']))

    def test_source_uv_nan_is_reported_without_repair(self):
        values = [0, 0, float('nan'), 0, 0, 1, 1, 1]
        (self.root / 'Base.bsa').write_bytes(bsa(nif(textured=True, uv_sets=[values])))
        report = self.run_audit(False)
        model = next(a for a in report['assets'] if a['path'].endswith('.nif'))
        self.assertEqual(model['uv'][0]['nonfiniteVertices'], [1])
        self.assertEqual(model['uv'][0]['referencedNonfiniteVertices'], [1])
        self.assertTrue(any(i['kind'] == 'nonfinite_geometry' for i in report['issues']))
        affected = model['uv'][0]['nonfiniteTriangles']
        self.assertEqual(len(affected), 2)
        self.assertTrue(all(t['doubleArea'] == 1 for t in affected))

    def test_explicit_local_uv_repair_preserves_finite_pairs_and_geometry(self):
        for version in [0x0a020000, 0x14000004]:
            with self.subTest(version=version):
                values = [0, 0, float('nan'), 0, 0, 1, 1, 1]
                source = nif(version, textured=True, uv_sets=[values])
                (self.root / 'Base.bsa').write_bytes(bsa(source))
                report = self.run_audit(False)
                model = next(a for a in report['assets'] if a['path'].endswith('.nif'))
                repaired, edits = repairs.repair_nif(source, model)
                self.assertEqual(len(edits), 1)
                self.assertEqual(edits[0]['vertex'], 1)
                self.assertEqual(edits[0]['method'], 'finite-edge-neighbours')
                self.assertEqual(len(source), len(repaired))
                (self.root / 'Base.bsa').write_bytes(bsa(repaired))
                fixed = self.run_audit()
                asset = next(a for a in fixed['assets'] if a['path'].endswith('.nif'))
                self.assertEqual(asset['geometry'], model['geometry'])
                actual = asset['uv'][0]['sample']
                self.assertTrue(all(math.isfinite(v) for v in actual))
                self.assertEqual(actual[:2], values[:2])
                self.assertEqual(actual[4:], values[4:])

    def test_uv_repair_uses_unambiguous_duplicate_and_rejects_no_source(self):
        positions = [(0, 0, 0), (0, 0, 0), (1, 0, 0)]
        pairs = [(float('nan'), 0), (3, -2), (5, 7)]
        result, edits = repairs.reconstruct_uvs(positions, pairs, [])
        self.assertEqual(result[0], pairs[1])
        self.assertEqual(edits[0]['method'], 'identical-position')
        self.assertEqual(result[1:], pairs[1:])
        with self.assertRaises(ValueError):
            repairs.reconstruct_uvs([(0, 0, 0)], [(float('nan'), 0)], [])

    def test_local_repair_profile_wins_and_manifest_is_reproducible(self):
        source = nif(textured=True, uv_sets=[[0, 0, float('nan'), 0, 0, 1, 1, 1]])
        (self.root / 'Base.bsa').write_bytes(bsa(source))
        self.run_audit(False)
        output = Path(self.tmp.name) / 'repairs'
        command = [sys.executable, str(Path(repairs.__file__)), '--profile', str(self.root / 'profile.json'),
                   '--audit', str(self.report_path), '--output', str(output)]
        subprocess.run(command, check=True, capture_output=True)
        manifest = (output / 'manifest.json').read_bytes()
        subprocess.run(command, check=True, capture_output=True)
        self.assertEqual((output / 'manifest.json').read_bytes(), manifest)
        subprocess.run([PROBE, '--scene-asset-audit', str(output / 'profile.json'),
                        str(self.root / 'scope.json'), str(output / 'audit.json')],
                       check=True, capture_output=True)
        report = json.loads((output / 'audit.json').read_text())
        model = next(a for a in report['assets'] if a['path'].endswith('.nif'))
        self.assertEqual(model['provider'], 'Local TES4 asset repairs')
        self.assertEqual(model['archive'], '')
        self.assertTrue(report['passed'])

    def test_repair_overlay_paths_reject_traversal(self):
        for path in ['../outside.dds', '/absolute.dds', 'c:/outside.dds']:
            with self.assertRaises(ValueError):
                repairs.safe_target(self.root, path)

    def test_missing_required_archive_rejected(self):
        self.profile['archives'][0]['path'] = str(self.root / 'Absent.bsa')
        self.assertIsNone(self.run_audit(False))

    def test_corrupt_archive_rejected(self):
        (self.root / 'Base.bsa').write_bytes(b'BSA\0')
        self.run_audit(False)

    def test_missing_required_master_rejected(self):
        (self.root / 'Base.esm').write_bytes(plugin(master='Absent.esm'))
        self.run_audit(False)


if __name__ == '__main__':
    unittest.main()
