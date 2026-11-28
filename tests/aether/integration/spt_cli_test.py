"""Synthetic SPT CLI JSON and VFS winner regression checks; no game data."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib

mode, executable = sys.argv[1:]
def fixture(seed=17):
    return struct.pack('<II',1000,12)+b'__IdvSpt_02_'+struct.pack('<IIIII',2005,seed,1014,4,6999)
def archive(contents):
    folder=b'trees\0'; name=b'synthetic.spt\0'; start=52
    offset=start+1+len(folder)+16+len(name)
    payload=struct.pack('<I',len(contents))+zlib.compress(contents)
    return struct.pack('<4s8I',b'BSA\0',103,36,7,1,1,len(folder),len(name),1)+struct.pack('<QII',0,1,start+len(name))+bytes([len(folder)])+folder+struct.pack('<QII',0,len(payload),offset)+name+payload

def run(args, code):
    p=subprocess.run([executable,*map(str,args)],capture_output=True,text=True)
    assert p.returncode==code,(p.returncode,p.stdout,p.stderr)
    return p
with tempfile.TemporaryDirectory() as root:
    root=Path(root)
    if mode=='cli':
        asset=root/'test.spt';asset.write_bytes(fixture())
        result=json.loads(run(['inspect','spt','--profile','oblivion',asset],4).stdout)
        assert result['unsupported']=={'tag':6999,'offset':36,'remaining_bytes':4}
        assert result['fields'][0]['value']==17 and not result['generation_supported']
        assert result['fields'][1]=={'tag':1014,'offset':28,'size':8,'value':4}
        asset.write_bytes(fixture()[:-4])
        assert json.loads(run(['inspect','spt','--profile','oblivion',asset],0).stdout)['status']=='known-prefix-at-eof'
        asset.write_bytes(fixture()[:10])
        assert json.loads(run(['inspect','spt','--profile','oblivion',asset],4).stdout)['error']=='truncated'
        asset.write_bytes(fixture()[:20]+struct.pack('<II8fI',10002,1,0,0,1,0,1,1,0,1,11999))
        result=json.loads(run(['inspect','spt','--profile','oblivion',asset],4).stdout)
        assert result['fields'][0]=={'tag':10002,'offset':20,'size':40,'value':[0,0,1,0,1,1,0,1]}
        assert result['unsupported']=={'tag':11999,'offset':60,'remaining_bytes':4}
        assert not result['generation_supported']
        # A complete wind section and collision primitive, with an unsupported tail.
        asset.write_bytes(fixture()[:20]+struct.pack('<IIIII4fI',11000,11002,2,11001,12002,-1,2,3,4,17999))
        result=json.loads(run(['inspect','spt','--profile','oblivion',asset],4).stdout)
        assert result['fields'][3]=={'tag':12002,'offset':36,'size':20,'value':[-1,2,3,4]}
        assert result['unsupported']=={'tag':17999,'offset':56,'remaining_bytes':4}
        assert not result['generation_supported']

        asset.write_bytes(fixture()[:20]+struct.pack('<III',19000,19002,0x7fc00000)+struct.pack('<II8fIII',19001,20005,0,0,1,0,1,1,0,1,21000,0x3f800000,22000)+b'\x01')
        result=json.loads(run(['inspect','spt','--profile','oblivion',asset],0).stdout)
        assert result['status']=='known-prefix-at-eof' and not result['generation_supported']
        assert result['fields'][1]=={'tag':19002,'offset':24,'size':8,
            'value':{'encoding':'hex','semantics_supported':False,'data':'0000c07f'}}
        assert result['fields'][3]['value']==[0,0,1,0,1,1,0,1]

        # Complete synthetic initial tree with one level and one leaf map.
        tags=[1002,2000,2001,2002,2003,2005,2006,2007,1014,1016]
        tags+=list(range(6000,6018))+[1017,1015,1003,1004]
        tags += [3000,3001,3002,3003,3004,3009,3010,3005,3006,3007,3008,1009,1006,1007]
        tags+=list(range(4000,4008))+[1008,1010,1005,1011]+list(range(5000,5007))+[1012,1001]
        contents=bytearray(fixture()[:20]);offsets={}
        markers={1002,1016,1017,1015,1003,1004,1009,1007,1008,1010,1005,1011,1012,1001}
        byte_tags={2002,6015,6016,3003,3009,3006,4000,5006}
        vectors={4001,4004,4005,4006,5000,5001,5002,5003,5004}
        for tag in tags:
            offsets[tag]=len(contents);contents+=struct.pack('<I',tag)
            if tag in markers: continue
            if tag in byte_tags: contents+=bytes([0])
            elif tag in vectors: contents+=struct.pack('<3f',0,0,0)
            elif tag in {1014,1006}: contents+=struct.pack('<I',1)
            else: contents+=struct.pack('<I',0) # Empty strings/blobs or zero scalar.
        asset.write_bytes(contents)
        result=json.loads(run(['inspect','spt','--profile','oblivion',asset],0).stdout)
        tree=result['tree_structure']
        assert tree['status']=='validated' and tree['validated_bytes']==len(contents)
        assert not tree['generation_supported']
        assert tree['levels']==[{'first_field':tags.index(1016),'field_count':20,
            'offset':offsets[1016],'size':offsets[1017]+4-offsets[1016]}]
        assert tree['leaf_maps']==[{'first_field':tags.index(1007),'field_count':10,
            'offset':offsets[1007],'size':offsets[1008]+4-offsets[1007]}]
        struct.pack_into('<I',contents,offsets[1014]+4,2)
        asset.write_bytes(contents)
        result=json.loads(run(['inspect','spt','--profile','oblivion',asset],0).stdout)
        assert result['status']=='known-prefix-at-eof' # Wire inspection still succeeds.
        assert result['tree_structure']['status']=='unvalidated'
        assert result['tree_structure']['offset']==offsets[1014]
        assert result['tree_structure']['context']=='SPT level count mismatch'

        spline=b'BezierSpline 0 1 0 { 2 0 1 1 0 0.25 1 0 1 0 0.5 }'
        asset.write_bytes(fixture()[:20]+struct.pack('<II',6004,len(spline))+spline)
        result=json.loads(run(['inspect','spt','--profile','oblivion',asset],0).stdout)
        decoded=result['splines'][0]
        assert decoded['status']=='control-points-decoded' and not decoded['evaluation_supported']
        assert decoded['field_index']==0 and decoded['payload_offset']==28
        assert decoded['payload_size']==len(spline)
        assert result['fields'][0]['value']['data']==spline.hex()
        assert decoded['control_points'][0]['weight']['value']==0.25
        assert decoded['control_points'][1]['position'][0]['value']==1
        for point in decoded['control_points']:
            for number in point['position']+point['tangent']+[point['weight']]:
                token=spline[number['offset']-28:number['offset']-28+number['size']]
                assert float(token)==number['value']
        bad=spline.replace(b'0.25',b'nan')
        asset.write_bytes(fixture()[:20]+struct.pack('<II',6004,len(bad))+bad)
        result=json.loads(run(['inspect','spt','--profile','oblivion',asset],0).stdout)
        assert result['status']=='known-prefix-at-eof'
        assert result['splines'][0]['status']=='uninterpreted'
        assert result['splines'][0]['offset']==28+bad.index(b'nan')
        assert result['fields'][0]['value']['data']==bad.hex()

    else:
        data=root/'Data';mod=root/'Mod'
        for directory,seed in [(data,17),(mod,88)]:
            (directory/'trees').mkdir(parents=True)
            (directory/'trees'/'synthetic.spt').write_bytes(fixture(seed))
        profile=root/'profile.json'
        profile.write_text(json.dumps({'version':1,'name':'Synthetic SPT','game':'oblivion',
            'data_root':str(data),'plugins':[], 'layers':[{'id':'override','name':'Override','path':str(mod),'priority':1}]}))
        report=root/'report.json';run([profile,report],4)
        result=json.loads(report.read_text());assert result['summary']['assets']==1
        row=result['assets'][0];assert row['inspection']['fields'][0]['value']==88
        assert row['inspection']['fields'][1]['value']==4
        assert row['inspection']['unsupported']['tag']==6999
        assert row['provider']['id']=='override' and row['provider']['fingerprint']
        assert result['summary']['unsupported_tails']==1
        for directory in [data,mod]: (directory/'trees'/'synthetic.spt').unlink()
        (data/'Base.bsa').write_bytes(archive(fixture(123)))
        config=json.loads(profile.read_text());config['archives']=[{'path':str(data/'Base.bsa'),'required':True}]
        profile.write_text(json.dumps(config));run([profile,report],4)
        row=json.loads(report.read_text())['assets'][0]
        assert row['inspection']['fields'][0]['value']==123
        assert row['provider']['archive'] and row['provider']['fingerprint']
print('SPT JSON checks passed')
