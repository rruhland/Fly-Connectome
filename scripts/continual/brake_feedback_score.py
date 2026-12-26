"""CL1462. Independent blade and contact measurements after the first brake."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import brake_feedback as model, early_room as prior
from .brake_feedback import STEP,ORDER
from .signed_effect_score import fork,source,PANELS,run_length
from .departure_turns import turns

ROOT = Path('artifacts/cl1462_brake_feedback')


@contextmanager
def motion():
    src = fork.source()
    start,end = src.index('double gap0='),src.index('face=next; n0=n;')
    code = src[:start]+'''
            if(k==22 && j<limit){
                auto row=hits+5*j;
                row[0]=1000*next[2]; row[1]=1000*next[1]; row[2]=asin(n[1])/rad;
                row[3]=(s.at+j+f)/30; row[4]=flex;
            }
            '''+src[end:]
    with patch.object(fork,'source',lambda:code),fork.runtime() as sim:
        yield sim


def measure(sim,kin,r,raw,memory):
    # Changes in legal issued counts at the brake can be computed separately
    # per axis. The first simultaneous request has an identical earlier prefix.
    menu,j = prior.play(r,'brake',np.array([0,-1,1]))
    assert j is not None
    np.testing.assert_array_equal(menu[0],r['commands'][0])
    lo,hi = menu[1:,j,1:4]-menu[0,j,1:4]
    memory.begin()
    origin = np.array(raw['prefix']['origin'][1:4])
    for i,t in enumerate(raw['trace']):
        if not t['started']:
            continue
        memory.observe(np.array(t['encoder']))
        if i==j+r['cut']:
            edits,info = memory.decide(lo,hi)
        memory.accept(np.subtract(t['issued'][1:4],origin))
    u,index = prior.play(r,'brake',edits)
    assert index==j and (u[:,:j]==menu[:1,:j]).all()
    np.testing.assert_array_equal(u[:,j,1:4]-u[0,j,1:4],edits)
    p = r['params']
    assert abs(u).max()<=34 and abs(u-p[110:115]).max()<=34 and abs(np.diff(u,axis=1)).max()<=8
    out = sim(p,u)
    np.testing.assert_allclose(out[0,out[0,:,3]>0],r['checks'][0],rtol=0,atol=1e-7)
    pose = kin(p,u,limit=j+2)[:,j+1,:3]
    change = pose-pose[0]
    def count(tape):
        cmd = tape[r['lock']-1:r['length']]*STEP
        return sum(rapid for axis in cmd.T for sign,rapid in turns(axis).values())
    return dict(seed=r['seed'],offer=r['offer'],group=r['group'],at=j,prior_reads=j-r['lock'],
                low=lo.tolist(),high=hi.tolist(),info=info,edits=edits.tolist(),changes=change.tolist(),
                runs=[run_length(h) for h in out],turns=[int(count(t)) for t in u])


def summarize(rows):
    out = {}
    for i,mode in enumerate(ORDER):
        moves = [r for r in rows if any(r['edits'][i])]
        change = np.array([r['changes'][i] for r in moves]).reshape(-1,3)
        e = np.array([r['info']['residual'][0] for r in moves])
        y = np.array([r['info']['effect'][i] for r in moves])
        gains = [r['seed'] for r in rows if r['runs'][i]>r['runs'][0]]
        losses = [r['seed'] for r in rows if r['runs'][i]<r['runs'][0]]
        # Use the same updating model's residual to compare all overrides.
        out[mode] = dict(n=len(moves),first=sum(r['offer']==0 for r in moves),
                         single=sum(np.count_nonzero(np.array(r['low'])!=r['high'])==1 for r in moves),
                         change=abs(change).sum(0).tolist(),prior=float(abs(e).sum()),
                         remaining=float(abs(e-change[:,0]).sum()),predicted=float(abs(y).sum()),
                         closer=int((abs(e-change[:,0])<abs(e)).sum()),gains=gains,losses=losses,
                         hits=sum(r['runs'][i] for r in rows),pairs=sum(r['runs'][i]>=2 for r in rows),
                         turns=int(sum(r['turns'][i] for r in rows)))
    return dict(eligible=sum(r['info'] is not None for r in rows),modes=out)


def main():
    start = process_time()
    src = prior.ROOT/'results.json'
    files = {Path(__file__),Path(model.__file__),Path(__file__).with_name('departure_turns.py'),
             ROOT/'PROTOCOL.md',ROOT.parent/'cl1460_signed_authority/README.md',src,
             *map(Path,json.loads(src.read_text())['pins'])}
    data = {}
    with fork.runtime() as sim,motion() as kin:
        for panel,folder in PANELS.items():
            reference = json.loads((source.ROOT/(panel+'.json')).read_text())['rows']
            rows = []
            for g in range(4):
                memory = model.Credit()
                path = folder/'vision'/'local'/f'part-{g}.json.gz'
                raw = json.loads(gzip.decompress(path.read_bytes()))
                for r,x in zip(reference[g*8:g*8+8],raw[:8],strict=True):
                    assert r['seed']==x['seed']
                    rows.append(measure(sim,kin,r,x,memory))
            stats = summarize(rows)
            data[panel] = dict(rows=rows,stats=stats)
            print(panel,stats['eligible'],[(k,v['n'],v['hits']) for k,v in stats['modes'].items()])
    out = dict(order=ORDER,results=data,cpu=process_time()-start,
               pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,default=lambda v:v.item())+'\n')


if __name__=='__main__':
    main()
