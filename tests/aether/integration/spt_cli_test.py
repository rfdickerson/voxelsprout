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
