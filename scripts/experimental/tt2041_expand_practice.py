"""Measure all TT2036 movements on previously unused rapid approaches."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2040_effect_ranks as R, tt1781_depth_cue as Q, tt1823_low_games as A
from .tt4_transfer_trial import _hash,_read,_write

H,W = R.H,R.W
P,D = H.P,H.T.D
ROOT = Path('artifacts/tt2041_expand_practice')
PLAN = ROOT/'protocol.json'
PANELS = [1451,1502,1507,1543,1823]


def design():
    ROOT.mkdir()
    paths = [Path(m.__file__) for m in (D,D.B,P,P.E,H,H.T,H.B.K,A,A.partner,Q,R)]
    paths += [Path(__file__),Q.PLAN,H.PLAN,H.C.PLAN,H.B.K.DATA,H.C.H.L.BANK,
              H.ROOT/'summary.json',W.L.ROOT/'summary.json',A.PLAN,A.ROOT/'prior.json']
    earlier,_,_,_,_ = H.load()
    held = [r['release'] for r in earlier[:188]]
    for r in _read(H.C.H.ROOT/'prior/summary.json')['rows']:
        pt = D.read(Path(r['f']))['points'][r['point']]
        held.append(W.L.H.A.A.finger(pt['shot']))
    sources = _read(W.L.ROOT/'summary.json')['sources']
    releases = set(held+[r['release'] for r in sources])
    launches = {r['launch'] for r in earlier+sources}
    p = _read(Q.PLAN)
    jobs = [(n,i,Path(path),p['pins'][path]) for n,i,path in p['sources'] if n in PANELS]
    jobs += [(1823,i,A.ROOT/f'prior-{i:02}.json.gz',v)
             for i,v in enumerate(_read(A.ROOT/'prior.json')['files'])]
    groups,seen = [],set()
    for panel,i,path,digest in jobs:
        assert _hash(path)==digest
        paths.append(path)
        for j,pt in enumerate(D.read(path)['points']):
            release = W.L.H.A.A.finger(pt['shot'])
            if pt['card']['id'] in launches or release in releases:
                continue
            rows = []
            for r in D.B.point_rows(pt,i,str(panel)):
                if r['leg'] and r['prefix'] not in seen:
                    seen.add(r['prefix'])
                    rows.append(dict(r,release=release))
            if rows:
                groups.append(dict(panel='tt1850' if panel==1823 else 'tt1366',f=str(path),j=j,rows=rows))
    note = dict(pins=W.T.G.B.A.pins(paths),groups=groups,offsets=[0],
        method='Expand earlier practice with disjoint TT1451/1502/1507/1543 prior '
        'arrivals and a separately marked TT1823 prior cohort under TT1850. '
        'Remove all TT2036 launches and releases, 13 lesson sources and duplicate '
        'bounce prefixes. Verify every ordinary award and departure. Keep the same '
        '61 alternatives. Compare unchanged TT1951 learner with old and accumulated '
        'earlier practice on 87 fixed transfers, then test separately on TT1823 '
        'without training on it. Preserve chosen feedback over the 87 then TT1823.',
        gate='Require at least three more online awards across 87 vs old 58 and '
        'no loss of total vs old on TT1823. Require no decline vs expanded frozen '
        'on aggregate and improvement over cold, shuffled and ordinary.')
    _write(PLAN,note)
    for slot in range(4):
        folder = ROOT/str(slot)
        folder.mkdir()
        _write(folder/'protocol.json',dict(note,groups=groups[slot::4],parent=_hash(PLAN)))
    print(len(groups),len(seen))


def study(slot):
    folder = ROOT/str(slot)
    return patch.multiple(D,ROOT=folder,PLAN=folder/'protocol.json',DATA=folder/'physical.npz',
                          OFFSETS=[0],PANELS=dict(D.PANELS,tt1850=A.partner))


def capture(slot):
    with study(slot):
        D.run(slot)
        assert not _read(D.ROOT/'summary.json')['errors']


def bank():
    with np.load(H.C.H.L.BANK) as b:
        coef,z = b['coef'],b['z']
    z = np.vstack([z,[r['chosen'] for r in _read(H.C.PLAN)['choices']]])
    with np.load(H.B.K.DATA) as f:
        fit = {k:f[k] for k in ('coef','keys','center')}
    bank = _read(H.PLAN)['bank']
    return coef,z,fit,bank


def motions(t,limits,coach):
    coef,z,fit,bank = coach
    first = W.T.motion(t['x'],t['ref'],limits,coef,z,0)
    u = np.zeros((len(bank),32,5))
    for k in ('prior','learned'):
        idx = [j for j,v in enumerate(bank) if v['kind']==k]
        q,eta = H.B.K.predict(t['x'],fit,k=='learned')
        u[idx] = H.T.motion(t['ref'],limits,q,eta,[bank[j]['z'] for j in idx])
    return np.concatenate([first,u])


def run(slot):
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    coach = bank()
    records = []
    with study(slot),P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in D.load(m,0):
            t = w['ticks'][0]
            u = np.concatenate([D.tape(pt,w['t'])[None],motions(t,m.limits,coach)])
            s = D.score(a,sim,c,latch,u)
            assert s['legal'][0]==r['paid'] and bool(s['approach'][0,18])==r['touched']
            records.append(dict(x=W.key([t],None,0),**{k:s[k] for k in ('legal','approach','exit','landing')}))
            print(len(records),r['launch'],int(s['legal'].sum()),flush=True)
        f = D.ROOT/'paired.npz'
        np.savez_compressed(f,**{k:np.stack([v[k] for v in records]) for k in records[0]})
        _write(D.ROOT/'paired.json',dict(data=_hash(f),cuts=_hash(D.ROOT/'summary.json')))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
