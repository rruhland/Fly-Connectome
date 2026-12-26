"""CL1400. Counterfactuals at identical expiry, lateral action and body history."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import pitch_space as run, next_pitch as pitch, return_drive as model
from .pitch_space import ROOT, DATA, fork, play

ORDER = ('next','old','room2','room5')


def simulate(test,r):
    p = np.array(r['params'])
    o = p[111:114]
    tape = np.array(r['commands'][0])
    start = r.get('decision',r['length'])
    tracks,stats = [],[]
    for idx,border in enumerate([0,0,2,5]):
        u = tape.copy()
        motor = pitch.Motor()
        motor.revised = idx!=1
        changed = held = peak = 0
        for j in range(start,r['length']):
            last,prev = u[j-1,1:4],u[j-2,1:4]
            _,at,ratio = r['update']
            d,_ = motor.propose(at-j,ratio,r['incoming'],r['response'],[0]*3,last-o,last-prev,.62)
            lo,hi = np.minimum(-34+border,last),np.maximum(34-border,last)
            x = np.clip(last+d,lo,hi)
            changed += int(not np.array_equal(x,last+d))
            held += int(np.array_equal(x,last) and any(d))
            peak = max(peak,float(np.max(abs(x-2*last+prev))))
            u[j,1:4] = x
        u[r['length']:,1:4] = u[r['length']-1,1:4]
        if idx==0:
            np.testing.assert_array_equal(u,tape,err_msg=str(r['seed']))
        assert abs(u).max()<=34 and abs(u-p[110:115]).max()<=34 and abs(np.diff(u,axis=0)).max()<=8
        tracks.append(u)
        stats.append([changed,held,peak])
    tracks = np.array(tracks)
    out = test(p,tracks)
    hits = model.base.power(out)
    return dict(seed=r['seed'],runs=hits.tolist(),history=r['history'],offer=r['offer'],
                contacts=out[:,:4].tolist(),costs=model.costs(tracks,(r,p)).tolist(),
                stats=stats,ticks=r['length']-start)


def main():
    started = process_time()
    data = json.loads(DATA.read_text())
    src = play.ROOT/'results.json'
    d = json.loads(src.read_text())
    files = {Path(run.__file__),Path(__file__),DATA,ROOT/'PROTOCOL.md',src,*map(Path,d['pins'])}
    with fork.runtime() as test:
        rows = [simulate(test,r) for r in data['rows'] if 'params' in r]
    result = {}
    for name,panel in d['panels'].items():
        group = [r for r in rows if r['history']==name]
        for r in group:
            assert panel['stats']['new']['runs'][str(r['seed'])]==r['runs'][0]
        n = np.array([r['runs'] for r in group])
        s = np.array([r['stats'] for r in group])
        affected = set(panel['gains']+panel['losses'])
        result[name] = dict(hits=n.sum(0).tolist(),pairs=(n>=2).sum(0).tolist(),triples=(n>=3).sum(0).tolist(),
                            changed=s[:,:,0].sum(0).tolist(),held=s[:,:,1].sum(0).tolist(),
                            ticks=sum(r['ticks'] for r in group),peak=s[:,:,2].max(0).tolist(),
                            costs=np.mean([r['costs'] for r in group],axis=0).tolist(),
                            examples={r['seed']:r['runs'] for r in group if r['seed'] in affected or len(set(r['runs']))>1})
        print(name,result[name])
    d = dict(order=ORDER,panels=result,rows=rows,cpu=data['cpu']+process_time()-started,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
