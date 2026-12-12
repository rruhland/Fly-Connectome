"""Shadow screen the exact TT2140 candidates without changing a partner choice."""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2141_rebound_audit as A, tt2130_deep_observations as H
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2142_rebound_support')
PLAN = ROOT/'protocol.json'
R,L = A.R,H.L
S = R.S
V = H.B.Z.J
W = H.W


def design():
    ROOT.mkdir()
    paths = [Path(__file__),Path(R.__file__),Path(S.__file__),Path(S.cells.__file__),
             Path(S.cells.stock.__file__),Path(S.reach.__file__),A.ROOT/'summary.json']
    _write(PLAN,dict(pins={**_read(A.ROOT/'summary.json')['pins'],**W.T.G.B.A.pins(paths)},
        method='Reissue every historical TT2140 command and check event identity. '
        'For every rejected vertical change, measure TT256 and TT261 support '
        'without time and velocity restrictions, and inspect the omitted TT261 '
        'high region with full timing. Preserve TT1180 choices. Test whether '
        'including high could add qualified options on at least two approaches.'))


def capture(p,*args):
    cert,path = S.certificate,p.flight.path
    samples,rises = [],[]
    def record(*a,**kw):
        f = path(*a,**kw)
        if a[3]==1 and len(f):
            rises.append(float(f[0,6]))
        return f
    def check(q,f):
        proof = cert(q,f)
        samples.append((rises[-1] if rises else None,f,proof is not None))
        return proof
    req = p.requests[-1]
    with patch.object(S,'certificate',check),patch.object(p.flight,'path',record):
        result = R.choose(p,*args)
    if 'rebound' in req:
        d = req['rebound']
        rows = []
        for u,f,ok in samples[:d['bounce']]:
            if abs(u-d['prior'])<1:
                continue
            supported = S.cells.stock.atlas()
            high = supported.screen(f,'high')
            sectors = [k for k in supported.sectors if supported.screen(f,k,timing=False) is not None]
            core = p.atlas.screen(f,timing=False)
            rows.append(dict(rise=u,qualified=ok,high=high,core=core is not None,sectors=sectors))
        assert len(rows)==d['available'] and sum(r['qualified'] for r in rows)==d['reachable']
        assert sum(ok for _,_,ok in samples[:d['bounce']])==d['qualified']
        capture.seen[req['leg']] = rows
    return result


def run(slot):
    from . import tt1785_depth_native as verify
    slot = int(slot)
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    a,_,_ = L.setup(slot)
    a.max_steps = 1000000
    cases = []
    with L.P.T.course(a),R.enabled(a),L.P.S.C.NEAR.local.partner.enabled([]),patch.object(S,'choose',capture):
        for i in range(slot,12,4):
            for p in _read(R.ROOT/'online'/f'fixed-{i:02}.json.gz')['points']:
                capture.seen = {}
                a.launch(p['shot'],card=p['card'])
                a.partner.reset(seed=p['card']['seed'])
                for cmd in p['actions']:
                    a.exchange(np.asarray(cmd),verify.W.W.motor.MP.FAR_COMMAND)
                assert verify.W.digest_json(a.events)==verify.W.digest_json(p['events'])
                for k,req in enumerate(p['placements']['requested'][:len(p['placements']['delivered'])]):
                    if 'rebound' in req:
                        rows = capture.seen[k]
                        assert len(rows)==req['rebound']['available']
                        cases.append(dict(launch=p['card']['id'],leg=k,rows=rows))
                print(i,len(cases),flush=True)
    _write(ROOT/f'part-{slot}.json',dict(cases=cases,plan=_hash(PLAN)))


def report():
    files = [ROOT/f'part-{j}.json' for j in range(4)]
    parts = list(map(_read,files))
    assert all(p['plan']==_hash(PLAN) for p in parts)
    prev = _read(A.ROOT/'summary.json')
    def key(c):
        return c['launch'],c['leg']
    cases = sorted([c for p in parts for c in p['cases']],key=key)
    for c,v in zip(cases,sorted(prev['candidates'],key=key),strict=True):
        assert key(c)==key(v) and len(c['rows'])==v['available']
        assert sum(r['qualified'] for r in c['rows'])==v['reachable']
    rows = [r for c in cases for r in c['rows'] if not r['qualified']]
    high = [key(c) for c in cases if any(r['high'] and not r['qualified'] for r in c['rows'])]
    return dict(pins=W.T.G.B.A.pins(files+[PLAN]),rejected=len(rows),
        geometry=sum(bool(r['core'] or r['sectors']) for r in rows),
        high_geometry=sum('high' in r['sectors'] for r in rows),
        timed_high=sum(r['high'] is not None for r in rows),opportunities=[list(k) for k in high],
        passed=len(high)>=2)


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s)
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
