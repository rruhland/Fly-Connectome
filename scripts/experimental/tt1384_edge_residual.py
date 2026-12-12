"""How much TT1382 exit error is concentrated near the blade edge?"""
from pathlib import Path
import numpy as np
from . import tt1381_motor_readout as E, tt1382_measure_response as H
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1384_edge_residual')
B = E.B


def describe(rows):
    y = np.array([r['paid'] for r in rows])
    e = np.array([r['errors'] for r in rows])
    a = np.array([r['offset'] for r in rows])>=70.
    b = np.array([r['estimated'] for r in rows])>=70.
    def stats(g):
        return dict(n=int(g.sum()),legal=int(y[g].sum()),large=int((e[g,1]>1.9).sum()),
                    fraction=((e[g]**2).sum(0)/(e**2).sum(0)).tolist(),
                    rms=np.sqrt((e[g]**2).mean(0)).tolist())
    return dict(actual=stats(a),inside=stats(~a),estimated=stats(b),other=stats(~b),
                matched=int((a&b).sum()))


def run(slot):
    ROOT.mkdir(exist_ok=True)
    result = _read(H.ROOT/'summary.json')
    assert _hash(H.PLAN)==result['protocol']
    files = [Path(__file__),Path(E.__file__),Path(E.C.__file__),B.MODEL,H.PLAN,H.ROOT/'summary.json']
    files += [Path(r['f']) for r in B.sources()]
    E.P.S.C.worker([slot])
    a = E.P.S.M.WORLD[0][0]
    m,arm,model = E.P.T.motor('prior'),B.R.Arm(),E.compressed()
    rows,seen = [],set()
    with E.P.T.course(a),E.P.S.C.NEAR.local.partner.enabled([]):
        for r,t in zip(B.sources(),result['rows'],strict=True):
            assert r['source']==t['source']
            if not t['errors'] or r['source'] in seen:
                continue
            seen.add(r['source'])
            pt = _read(Path(r['f']))['points'][r['j']]
            h = pt['placements']['delivered'][r['k']]['near_contact']
            offset = np.linalg.norm(np.array(h['location'])-h['racket'])
            w,tape,mem = E.X.initial(r)
            d,_ = E.X.raw(m,mem,w,tape,'prior')
            q = E.C.anticipate(B.state(w)[8:9,:15],d[None,4:14],m.limits,m.actor.gain,model)[0]
            z = E.C.strike(np.array([w['ticks'][10]['x']]),arm.pose(q)[None])[0]
            rows.append(dict(source=r['source'],launch=r['launch'],paid=r['paid'],
                             offset=1000*offset,estimated=1000*z[4],
                             errors=[v[4] for v in t['errors']]))
    assert len(rows)==result['stats']['n']
    stats = describe(rows)
    print(stats)
    _write(ROOT/'summary.json',dict(rows=rows,stats=stats,pins={
        str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}))


if __name__=='__main__':
    run(2)
