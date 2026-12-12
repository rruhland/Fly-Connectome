"""Rebuild +6 cuts for every physical follow-up of TT1502 and TT1507."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1507_new_target as N, tt1430_mixed_cuts as D
from .tt4_transfer_trial import _read,_write,_hash
P = D.P
ROOT = Path('artifacts/tt1540_after_six')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'physical.npz'


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (N,D,P,P.cache,D.B,P.R.O,N.L.O.S)]
    files += [Path(__file__),P.V.C.L.F.CPP]
    jobs = []
    for name,src in [('1502',N.L.ROOT),('1507',N.FOLDER)]:
        files += [src/'prior.json',src/'protocol.json']
        for i,h in enumerate(_read(src/'prior.json')['files']):
            f = src/f'prior-{i:02}.json.gz'
            assert _hash(f)==h
            files.append(f)
            for j,pt in enumerate(D.read(f)['points']):
                rs = [dict(r,f=str(f),j=j,k=r['leg']) for r in D.B.point_rows(pt,i,name) if r['leg']]
                if rs:
                    jobs.append(rs)
    assert sum(map(len,jobs))==40
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        jobs=jobs,method='All earned TT1502 and TT1507 prior receipts. Reissue natively to '
        'onset +6 with original partner. Verify archived encoders, original awards and '
        'separation velocities. Store opaque training snapshots only.'))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = P.T.motor('prior')
    sim = P.cache._env(a).engine.predict
    start = process_time()
    rows,cuts = [],[]
    for group in p['jobs']:
        u = group[0]
        pt = D.read(Path(u['f']))['points'][u['j']]
        with P.T.course(a),N.L.O.S.enabled(a),P.S.C.NEAR.local.partner.enabled([]):
            begin = 0
            for r in group:
                w = pt['windows'][r['k']]
                end = w['t']+6
                P.cache._replay(a,pt,begin,end,P.R.O.advance)
                begin = end
                args = D.args(w,m,6)
                np.testing.assert_array_equal(a.joints,args[1])
                c = P.cache._Cut.capture(a,args)
                latch = P.V.table_contact(pt['events'],end)
                z = D.score(a,sim,c,latch,D.tape(pt,end)[None])
                assert z['legal'][0]==r['paid'] and bool(z['approach'][0,18])==r['touched']
                v = z['exit'][0,2:5]
                if r['touched']:
                    expected = next(e['velocity'] for e in pt['events'] if e['step']>end
                                    and e.get('collider')=='learner_racket')
                    np.testing.assert_allclose(v,expected,rtol=0,atol=1.e-7)
                cuts.append(c)
                rows.append(dict(r,latch=latch,exit=v.tolist()))
            print(len(rows),round(process_time()-start,1),flush=True)
    P.V.X._npz(DATA,state=[c.state for c in cuts],received=[c.received for c in cuts])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),data=_hash(DATA),rows=rows,cpu=process_time()-start))


def load(m):
    s = _read(ROOT/'summary.json')
    assert s['protocol']==_hash(PLAN) and s['data']==_hash(DATA)
    with np.load(DATA) as f:
        for r,st,recv in zip(s['rows'],f['state'],f['received'],strict=True):
            w = D.read(Path(r['f']))['points'][r['j']]['windows'][r['k']]
            yield r,P.cache._Cut(st,recv,D.args(w,m,6))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
