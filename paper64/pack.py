"""PYTHONPATH=. python pack.py /path/to/top6_64.zip /path/to/events.json /path/to/new-build"""
from pathlib import Path
import json,sys,zipfile,hashlib,shutil
root=Path.cwd()
base=root/'models/top6_20261106'
z=zipfile.ZipFile(sys.argv[1])
out=Path(sys.argv[3])
out.mkdir(parents=True,exist_ok=True)
m=json.loads(z.read('original_manifest.json'))
assert m==json.loads((base/'manifest.json').read_text())
for fn in 'base_account dynamic_account exposure fund fund_parking_probe tariffs production_expansion/env trader_expansion/account forward_weekly/runtime forward_conc31/decision forecast_signal/data'.split():
 path=Path('research')/(fn+'.py')
 (out/path.parent).mkdir(exist_ok=True,parents=True)
 shutil.copyfile(path,out/path)
(out/'splits.json').write_text(json.dumps(json.loads(Path(sys.argv[2]).read_text())['split_events']))
pkg=out/'models'
(pkg/'actors').mkdir(parents=True)
for name,h in m['files'].items():
 f=Path('actors')/name if name!='normalization.npz' else Path(name)
 assert hashlib.sha256((base/f).read_bytes()).hexdigest()==h
 shutil.copyfile(base/f,pkg/f)
for algo,a in m['agents'].items():
 a['original_validation']=a.pop('validation')
 assert len(a['actors'])==32
 for seed in range(16,32):
  folder=f'{algo}_{seed}'
  info=json.loads(z.read(folder+'/training.json'))
  assert info['steps']==16000 and info['fold']==2026 and info['algo']==algo and info['seed']==seed
  for j in [0,1]:
   name=f'{algo}_{seed*2+j:02d}.npz'
   raw=z.read(f'{folder}/{j}.npz')
   (pkg/'actors'/name).write_bytes(raw)
   m['files'][name]=hashlib.sha256(raw).hexdigest()
   a['actors'].append(name)
m['mode']='paper only, first 32 original, all 64 extended'
m['source_archive_sha256']=hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()
(pkg/'manifest.json').write_text(json.dumps(m,indent=2))
shutil.copyfile(Path(__file__).with_name('paper.py'),out/'paper.py')
shutil.copyfile(Path(__file__).with_name("minutes.json"),out/"minutes.json")
