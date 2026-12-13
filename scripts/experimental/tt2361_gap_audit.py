"""Separate access to the face, successful departures and perturbation losses."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2360_coverage_gaps as T
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2361_gap_audit')
C,B,S = T.C,T.B,T.S


def load():
    assert all(_hash(Path(f))==h for f,h in _read(T.PLAN)['pins'].items())
    parts,files = [],[Path(__file__),T.PLAN,C.BANK]
    for j in range(3):
        f = T.ROOT/f'part-{j}.npz'
        files.extend([f,f.with_suffix('.json')])
        assert _read(files[-1])==dict(data=_hash(f),plan=_hash(T.PLAN))
        with np.load(f) as pack:
            parts.append(dict(pack))
    ix = np.argsort(np.concatenate([r['i'] for r in parts]))
    d = {k:np.concatenate([r[k] for r in parts])[ix] for k in parts[0]}
    b = C.combine()
    np.testing.assert_array_equal(d['i'],np.arange(S.N))
    np.testing.assert_array_equal(d['win'],b['paid'])
    np.testing.assert_array_equal(d['shifted'][:,:,:,0],b['shifts'])
    return d,b,files


def median(a):
    return float(np.median(a)) if len(a) else None


def report():
    d,b,files = load()
    obs = T.public()
    y = d['win']
    joint = y&b['shifts'].all(2)
    f = B.features(d['approach'],d['motion'])
    hit = ~f['miss']
    assert not (y&~hit).any()
    valid = np.column_stack([np.zeros(S.N,bool),~b['own']])
    covered = (valid&joint).any(1)
    lead = d['approach'][:,:,0]*60.-np.array([o['j'] for o in obs])[:,None]
    def describe(mask):
        def count(test):
            return int((mask&test).sum())
        partial = mask&y&~joint
        shift = d['shifted'][partial]
        lost = shift[:,:,0]==0.
        return dict(n=int(mask.sum()),hits=count(hit),face=count(f['face']),rim=count(f['rim']),
            won=count(y),face_won=count(f['face']&y),paired=count(joint),
            face_paired=count(f['face']&joint),lead=median(lead[mask&hit]),
            radius_mm=median(f['radial'][mask&hit]*1000),
            face_speed=median(f['speed'][mask&f['face']]),
            shift_losses=int(lost.sum()),still_face=int(shift[:,:,1][lost].sum()),
            now_rim=int(shift[:,:,2][lost].sum()),miss=int(shift[:,:,3][lost].sum()))
    rows = []
    for i,o in enumerate(obs):
        assert o['prefix']==b['prefix'][i]
        one = np.arange(S.N)[:,None]==i
        rows.append(dict(i=i,launch=o['launch'],leg=o['leg'],rise=o['j'],covered=bool(covered[i]),
            eta=float(d['eta'][i]),transfer=describe(one&valid),
            own=describe(one&np.column_stack([np.zeros(S.N,bool),b['own']]))))
    groups = {}
    for k,flag in [('covered',True),('gap',False)]:
        group = [r for r in rows if r['covered']==flag]
        score = describe(valid&(covered[:,None]==flag))
        score.update(arrivals=len(group),lead_by_arrival=median([r['transfer']['lead'] for r in group
            if r['transfer']['lead'] is not None]),own_paired=sum(r['own']['paired']>0 for r in group),
            with_face=sum(r['transfer']['face']>0 for r in group),
            with_face_win=sum(r['transfer']['face_won']>0 for r in group))
        groups[k] = score
    return dict(pins=S.W.T.G.B.A.pins(files),groups=groups,rows=rows)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['groups'])
    for r in s['rows']:
        g = r['transfer']
        print(r['i'],r['rise'],*[g[k] for k in ('hits','face','won','face_won','paired','lead')],
              r['own']['paired'])
