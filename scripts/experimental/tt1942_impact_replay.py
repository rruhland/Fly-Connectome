"""Does the +6 practice instrument predict the interventions with live feedback?"""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1941_impact_audit as B
from .tt4_transfer_trial import _hash,_read,_write

L,U = B.L,B.L.U
Z = L.K.R.Z
P,D = Z.P,Z.D
ROOT = Path('artifacts/tt1942_impact_replay')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'physical.npz'


def design():
    ROOT.mkdir()
    src = L.ROOT/'prior'
    files = [Path(m.__file__) for m in (L,U,Z,D,U.R,U.R.X)]+[Path(__file__),src/'prior.json']
    files.extend(L.ROOT/r/'protocol.json' for r in L.ROLES)
    groups = []
    for i,h in enumerate(_read(src/'prior.json')['files']):
        f = src/f'prior-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
        for j,pt in enumerate(D.read(f)['points']):
            rows = list(D.B.point_rows(pt,i,'tt1940'))[1:]
            if rows:
                groups.append(dict(panel='tt1366',f=str(f),j=j,rows=rows))
    assert sum(len(g['rows']) for g in groups)==_read(src/'prior.json')['coverage']['answered']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        offsets=[0,6],groups=groups,method='Retain all TT1940 prior follow-ups. '
        'Measure both previously fixed edits with refreshed servo and recorded vision '
        'on all eligible +6 cuts. Compare first matched awards with live outcomes '
        'and departure velocities. Record all 37 earlier actions for coverage only. '
        'No new policy selected.'))


def study():
    return patch.multiple(Z,ROOT=ROOT,PLAN=PLAN,DATA=DATA)


def capture(slot):
    with study():
        Z.capture(slot)
    assert not _read(ROOT/'summary.json')['errors']


def load(m,offset):
    with study():
        yield from Z.load(m,offset)


def run(slot):
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    params = _read(L.ROOT/'mean/protocol.json')['fixed']
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    rows,out = [],[]
    inject = P.V.C.B.inject
    U.R.compiler.cache_clear()
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]),patch.object(
            P.V.C.B,'inject',lambda code:U.instrument(inject(code))):
        for item in load(m,6):
            r,pt,w,c,latch = item
            x = w['ticks'][0]['x']
            if not U.eligible(x):
                continue
            edits = np.einsum('ij,jkl->ikl',np.vstack((U.params(),params)),U.basis(x))
            z,note = U.measure(a,sim,m,item,edits)
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],leg=r['leg'],**note))
            out.append({k:z[k] for k in ('legal','approach','exit','landing')})
    f = ROOT/'effects.npz'
    np.savez_compressed(f,**{k:np.stack([v[k] for v in out]) for k in out[0]})
    _write(ROOT/'practice.json',dict(data=_hash(f),source=_hash(ROOT/'summary.json'),rows=rows))


def grade():
    src = ROOT/'practice.json'
    audit = B.ROOT/'summary.json'
    s = _read(src)
    f = ROOT/'effects.npz'
    assert _hash(f)==s['data']
    with np.load(f) as d:
        y = d['legal'].astype(bool)
        vel = d['exit'][:,:,2:5]
    stats = {}
    for role,k in zip(L.ROLES,(0,37,27)):
        matched = []
        for r in _read(audit)['changes'].get(role,[]):
            if not r['matched']:
                continue
            i, = [i for i,v in enumerate(s['rows']) if v['launch']==r['launch'] and v['leg']==r['leg']]
            assert y[i,0]==r['paid'][0]
            actual = r['contact'][1].get('exit')
            error = float(np.max(abs(vel[i,k]-actual))) if actual is not None else None
            matched.append(dict(launch=r['launch'],leg=r['leg'],practice=bool(y[i,k]),
                                live=r['paid'][1],error=error))
        stats[role] = dict(legal=int(y[:,k].sum()),saved=int((y[:,k]&~y[:,0]).sum()),
            displaced=int((~y[:,k]&y[:,0]).sum()),matched=matched)
    _write(ROOT/'comparison.json',dict(practice=_hash(src),audit=_hash(audit),n=len(y),
        possible=int(y.any(1).sum()),stats=stats))
    print(len(y),int(y.any(1).sum()),stats)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
