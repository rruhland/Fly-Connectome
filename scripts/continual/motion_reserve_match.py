"""CL1817. Hold public first-approach commands fixed across simulated pitch responses."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from . import bounce_discovery_play as first, repeat_land as second
from .motion_reserve import ROOT,HARDWARE,PITCH
from .cycle_feedback_data import cpu

JS = Path(__file__).with_suffix('.cjs')


def tapes(public):
    table = list(csv.DictReader(public.decode().splitlines()))
    rows = [[r for r in table if int(r['id'])==i][:7] for i in range(51,59)]
    def read(k):
        return np.array([[[float(r[k+'_'+j+'_deg']) for j in PITCH] for r in a] for a in rows])
    y = read('enc')
    ms = [[float(r['read_ms']) for r in a] for a in rows]
    return read('cmd'),y-y[:,:1],ms


def one(source,i,commands):
    r, = json.loads(gzip.decompress(source.read_bytes()))
    a,b = (first,(i+i//4+i//8)%4) if r['seed']<181301 else (second,i//6%4)
    assert r['seed']==a.FIRST+i
    prefix = r['prefix']['prep']+r['trace'][:26]
    assert not any(s['started'] for s in r['trace'][:16])
    row = dict(curves=a.curves(i),sign=r['sign'],swap=bool(b%2),
               prefix=[v['issued'] for v in prefix],check=[v['measured'][1:4] for v in prefix[-16:]],
               tapes=commands.tolist())
    return json.loads(subprocess.check_output(['node',str(JS)],input=json.dumps(row).encode()))


def summarize(x):
    q = np.asarray(x).reshape(-1,7,3)
    def summary(y):
        return dict(n=len(y),positive=int((y>0).sum()),shoulder=[float(f(y)) for f in (min,np.median,max)])
    return {str(i):dict(all=summary(q[:,i,0]),elbow=summary(q[q[:,i,1]<=-1.,i,0]))
            for i in (3,4,5,6)}


def main():
    extra = ['plant_switch','execution_memory','recall_plant','recorded_motion','repeat_settling','lag_probe']
    files = [Path(__file__),JS,JS.with_name('motion_reserve.py'),ROOT/'PROTOCOL.md',
             Path(first.__file__),Path(second.__file__),Path('artifacts/cl696_desk_response/results.json'),
             *[JS.with_name(k+'.cjs') for k in extra]]
    public = subprocess.check_output(['git','show',HARDWARE])
    commands,y,ms = tapes(public)
    stats = dict(desk=summarize(y))
    data = {}
    for k,paths in [('frequency',[first.ROOT/f'active-{i}.json.gz' for i in range(20)]),
                    ('landing',[second.ROOT/str(i//24)/f'active-{i%24}.json.gz' for i in range(48)])]:
        files.extend(paths)
        data[k] = [one(p,i,commands) for i,p in enumerate(paths)]
        stats[k] = {m:summarize([r[m] for r in data[k]]) for m in ('rest','counts','ready')}
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files}
    pins[HARDWARE] = sha256(public).hexdigest()
    out = dict(stats=stats,pins=pins,ms=ms,cmd=commands.tolist(),encoder=y.tolist(),
               replay=data,cpu=cpu())
    with (ROOT/'matched.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
