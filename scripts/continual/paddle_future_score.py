"""CL1280. Exercise the native Ready numeric interface on archived simulation."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import paddle_future as future

ROOT = Path('artifacts/cl1280_paddle_future')
DONOR = ('cl1199_frame_play','guided')
PANELS = [('cl1164_short_margin','wide'),('cl1186_grip_pose_play','measured'),
          ('cl1253_drop_start','balanced'),('cl1272_elbow_play','online'),('cl1276_fitted_play','local')]


def convert(r,offset):
    # Only fields and units consumed by the local reader. No outcomes or geometry.
    trace = r['trace']
    active = next((t['obs']['now']+offset for t in trace if t['started']),None)
    x = dict(version=3,active=active,summary=dict(demo=False),samples=[],marks=[],exchanges=[])
    ref = r['prefix']['origin']
    for t in trace:
        s = t['obs']
        now = s['now']+offset
        for stamp,face in s['frames']:
            x['samples'].append(dict(sampled=now,stamp=stamp+offset))
            x['marks'].append([face,None,None])
        x['exchanges'].append(dict(sampled=now,q=np.deg2rad([0,*t['encoder'],0]).tolist(),
                                   ref=np.deg2rad(ref).tolist(),issued=np.deg2rad(t['issued']).tolist()))
        ref = t['issued']
    return x


def panel(source,files):
    name,role = source
    for g in range(4):
        path = ROOT.parent/name/f'part-{g}.json.gz'
        files.add(path)
        with gzip.open(path) as f:
            raw = [r for r in json.load(f) if r['role']==role and r['level'] is not None]
        assert len(raw)==8
        yield [(r['seed'],convert(r,100.+4*j)) for j,r in enumerate(raw)]


def report(records):
    def group(match):
        return future.summary([x for r in records for x in r['rows'] if match(r,x)])
    allrows = group(lambda r,x:True)
    first = group(lambda r,x:r['j']==0)
    later = group(lambda r,x:r['j']>0)
    early = group(lambda r,x:x['time']<=.20)
    omitted = []
    for i in range(4):
        m = group(lambda r,x:r['j']>0 and r['room']!=i)['mae']
        omitted.append({k:m[k]-m['online'] for k in ('frozen','reset','cold')})
    return dict(all=allrows,first=first,later=later,early=early,outside=omitted,
                used=sum(r['state']=='scored' for r in records))


def main():
    start = process_time()
    files = {Path(__file__),Path(future.__file__),ROOT/'PROTOCOL.md',future.arm.PRIOR,future.response_check.PRIOR,
             Path(future.arm.__file__),Path(future.response_check.__file__),Path(__file__).with_name('cross_axis.py')}
    learner = future.Session(np.zeros(future.DIM))
    for history in panel(DONOR,files):
        for _,x in history:
            learner.drop(x)
    w = learner.cold.weights()
    future.PRIOR.write_text(json.dumps(w.tolist(),allow_nan=False)+'\n')
    files.add(future.PRIOR)
    data = {}
    for name,k in PANELS:
        records = []
        for g,history in enumerate(panel((name,k),files)):
            learner = future.Session(w)
            for j,(seed,x) in enumerate(history):
                case = learner.drop(x)
                for row in case['rows']:
                    row.pop('x')
                records.append(dict(room=g,j=j,seed=seed,**case))
                if k=='online' and not g and j<2:
                    dest = ROOT/f'sample-{j+1}.json'
                    dest.write_text(json.dumps(x,allow_nan=False)+'\n')
                    files.add(dest)
        stats = report(records)
        data[name] = dict(stats=stats,records=records)
        print(name,stats['used'],stats['later'],flush=True)
    out = dict(panels=data,cpu=process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
