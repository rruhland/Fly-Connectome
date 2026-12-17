"""CL422. Audit matched awards after a change in spin at the first cue."""
from pathlib import Path
import numpy as np
from . import spin_exchange as trial
from .spin_exchange import ROOT,ROLES,prior,digest,_read,_write


def score(rows):
    metrics = {}
    def array(key):
        return np.array([[v[key] for v in r['outcomes']] for r in rows])
    hit,legal,stable = array('hit'),array('side')!=0,array('stable')
    assert not (stable&~legal).any() and not (legal&~hit).any()
    spins = np.array([r['spins'] for r in rows])
    for j,role in enumerate(ROLES):
        paired = [r['outcomes'] for i,r in enumerate(rows) if hit[i,0] and hit[i,j]]
        pos = np.array([np.subtract(v[j]['position'],v[0]['position']) for v in paired])
        tau = np.array([v[j]['tick']-v[0]['tick'] for v in paired])
        def ids(mask):
            return [[r['id'],r['leg']] for r,use in zip(rows,mask,strict=True) if use]
        def quant(x):
            return np.percentile(x,[10,50,90]).tolist()
        metrics[role] = dict(legal=int(legal[:,j].sum()),hit=int(hit[:,j].sum()),stable=int(stable[:,j].sum()),
            saved=ids(~legal[:,0]&legal[:,j]),lost=ids(legal[:,0]&~legal[:,j]),
            lost_stable=ids(stable[:,0]&~legal[:,j]),changed=int(np.sum(legal[:,0]!=legal[:,j])),
            spin=quant(np.linalg.norm(spins[:,0]-spins[:,j],axis=1)),paired=len(paired),
            mm=quant(1000*np.linalg.norm(pos,axis=1)),ticks=quant(abs(tau)))
    return metrics


def report():
    files = {Path(__file__),Path(trial.__file__)}
    blocks,cost = [],0.
    for slot in range(4):
        p = ROOT/f'case-{slot}.json.gz'
        files.add(p)
        d = _read(p)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cost += d['cpu']
        rows = d['rows']
        spins = np.array([r['spins'][0] for r in rows])
        for i,(r,o) in enumerate(zip(rows,_read(prior.ROOT/p.name)['rows'],strict=True)):
            j = (i+len(rows)//2)%len(rows)
            assert r['donor']==j and r['outcomes'][0]==o['outcomes'][0]
            np.testing.assert_array_equal(r['spins'],[spins[i],spins[j],np.zeros(3),np.median(spins,axis=0)])
        blocks.append(rows)
    a,b = blocks[0]+blocks[1],blocks[2]+blocks[3]
    assert (len(a),len(b))==(81,55)
    panels = dict(A=score(a),B=score(b),total=score(a+b))
    v = panels['total']['donor']
    advance = (v['changed']>=10 and len(v['lost_stable'])>=4
               and min(panels[k]['donor']['changed'] for k in ('A','B'))>=3)
    return dict(panels=panels,advance=advance,cpu=cost,branches=sum(r['branches'] for r in a+b),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for p,g in d['panels'].items():
        for k,v in g.items():
            print(p,k,v['hit'],v['legal'],v['stable'],len(v['saved']),len(v['lost']),len(v['lost_stable']),
                 *[round(v[m][1],3) for m in ('spin','mm','ticks')])
    print(d['advance'],d['cpu'],d['branches'])
