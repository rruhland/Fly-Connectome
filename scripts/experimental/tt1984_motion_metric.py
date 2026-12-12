"""Estimate which approach differences matter from changes in awards."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1982_arc_library as R
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1984_motion_metric')
PLAN = ROOT/'protocol.json'
W,S,N = R.W,R.H.L.S,R.W.N


def design():
    ROOT.mkdir()
    files = [Path(__file__),R.PLAN,Path(W.V.__file__),Path(S.__file__)]
    files += [g.ROOT/'summary.json' for g in W.GROUPS]
    files += [R.H.ROOT/'prior/summary.json']
    _write(PLAN,dict(pins=W.T.G.B.A.pins(files),
        method='TT1951 whole strokes only. Replace the first six optical coordinates '
        'by TT1730 projected side, height, time, velocity at fixed depth. Compare '
        'to raw TT1453 and to projecting further into a metric learned from '
        'paired practice outcomes. Pool local feature differences weighted by '
        'Jaccard distance of sets of winning actions. Accentuate directions '
        'associated with change and suppress invariant directions. Preserve '
        'mean squared distance. Train metric once on first 133 including '
        'zero-winner rows, then same regularized outcome learning. Compare '
        'permuted metric labels. Archived 55 plus 32 in order. Distinct '
        'launches from training but previously examined. Audit choices and '
        'replacements individually including 9601 and 7346.',
        gate='Seek two net wins beyond raw online and frozen, no more than one '
        'displacement and a gain on both panels vs ordinary. Require advantage '
        'over projection and permuted metric to credit metric learning.'))


def project():
    rows,x,y = R.previous()
    source = [v for g in W.GROUPS for v in _read(g.ROOT/'summary.json')['rows']]
    source.extend(_read(R.H.ROOT/'prior/summary.json')['rows'])
    q = x.copy()
    for i,(r,s) in enumerate(zip(rows,source,strict=True)):
        assert r['prefix']==s['prefix']
        b = W.V.flight(s['onset'])
        b[[0,3]] *= -W.M.side(s['onset'])
        np.testing.assert_allclose(b[0]/.055,x[i,0])
        q[i,:6] = b/[.055,.055,.025,1.4,.65,.8]
    return rows,x,q,y


def metric(x,y):
    a,b = np.triu_indices(len(x),1)
    d = x[a]-x[b]
    w = np.exp(-np.sum(d*d,axis=1)/18.)
    change = np.sum(y[a]^y[b],axis=1)/np.maximum(1,np.sum(y[a]|y[b],axis=1))
    def moments(v):
        return (d.T*v)@d/v.sum()+.25*np.eye(x.shape[1])
    similar,different = moments(w*(1-change)),moments(w*change)
    mat = np.linalg.inv(similar)-np.linalg.inv(different)
    value,axes = np.linalg.eigh(mat)
    gain = axes*np.sqrt(1+np.maximum(value,0))
    return gain*np.sqrt(np.var(x,axis=0).sum()/np.var(x@gain,axis=0).sum())


def audit(rows,y,stats):
    result = {}
    for k,v in stats.items():
        decisions = v['online']['actions']
        f = v['frozen']['actions']
        total = np.zeros(2,int)
        differences = []
        for i,(a,b) in enumerate(zip(decisions,f,strict=True),N):
            paid = bool(y[i,a])
            total[int(i>=188)] += paid
            if a!=b:
                differences.append(dict(launch=rows[i]['launch'],leg=rows[i]['leg'],
                    online=a,frozen=b,paid=[paid,bool(y[i,b])]))
        result[k] = dict(legal=total.tolist(),changed=differences)
    return result


def report():
    rows,x,q,y = project()
    perm = np.random.default_rng(19841212).permutation(y[:N])
    variants = dict(raw=x,projected=q,learned=q@metric(q[:N],y[:N]),
                    permuted=q@metric(q[:N],perm))
    stats = {k:{m:S.evaluate(v,y,m,N) for m in S.MODES} for k,v in variants.items()}
    trace = audit(rows,y,stats)
    def gate(k):
        on = stats[k]['online']
        return bool(on['lost']<=1 and min(np.array(trace[k]['legal'])-[31,20])>0
            and on['paid']>=max(stats['raw']['online']['paid'],stats[k]['frozen']['paid'])+2)
    learned = stats['learned']['online']['paid']
    return dict(plan=_hash(PLAN),trace=trace,stats=stats,
        projection_pass=gate('projected'),metric_pass=gate('learned') and
        learned>max(stats[k]['online']['paid'] for k in ('projected','permuted')))


if __name__=='__main__':
    design()
    s = report()
    _write(ROOT/'summary.json',s)
    for k,v in s['stats'].items():
        print(k,s['trace'][k],{m:r['paid'] for m,r in v.items()})
