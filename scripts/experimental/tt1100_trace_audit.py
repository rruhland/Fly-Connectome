"""Identify usable rehearsal cases when TT951 truncates before +10."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import tt1100_early_rehearsal as E
from .tt4_transfer_trial import _hash, _read, _write

ROOT = E.ROOT
PLAN = ROOT/'trace-protocol.json'
OUT = ROOT/'trace-checks.npz'
SUMMARY = ROOT/'trace-summary.json'


def design():
    assert not PLAN.exists()
    files = [Path(__file__),E.PLAN,Path(E.__file__)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='The first TT1100 run stopped on a one-sample TT951 trace. A separate '
        'precheck found two truncated cases and one with a mismatched +10 body. '
        'Keep the original limits on q, prev and ref. Exclude only unreliable traces '
        'from practice, with no rule for excluding shots at deployment or assessment. '
        'Report the error on the recomputed tail separately from the body as the '
        'limit applies to body reconstruction. Record both fixed and refreshed scores.',
        gate='Need at least five reliable traces including both wins, all their '
        'awards unchanged, and at least two refreshed teacher changes successful.'))


def run():
    for f in (PLAN,E.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    begin = process_time()
    a,m = E.X.F._world(0),E.Y.motor('early')
    rows = []
    with E.Y.course(a),E.Y.G.S.C.NEAR.local.partner.enabled([]):
        sim = E.X.F._env(a).engine.predict
        for i,cut,p,hint,paid in E.training(m):
            cut.restore(a)
            d = np.repeat(p['raw'][None],2,axis=0)
            d[1,:4] += hint
            y = E.traced(sim,cut.args,d)
            length = int(np.isfinite(y['trace'][0,:,6]).sum())
            error,tail,review = np.nan,np.nan,[-1,-1]
            if np.isfinite(y['trace'][:,4,6]).all():
                old,new,e = E.trials(sim,cut.args,m,p,np.stack([np.zeros_like(hint),hint]))
                error,tail = e[0],np.max(abs(new['drive'][0]-p['raw']))
                review = new['legal'].astype(int)
            rows.append(dict(index=i,cue=p['cue'],paid=paid,raw=p['raw'],delta=hint,length=length,
                             error=error,tail=tail,fixed=y['legal'],updated=review))
    d = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    good = d['error']<1e-11
    agree = (d['paid']==d['fixed'][:,0])&(d['paid']==d['updated'][:,0])
    gain = good&~d['paid']&(d['updated'][:,1]==1)
    np.savez_compressed(OUT,**d,reliable=good)
    ok = good.sum()>=5 and not (d['paid']&~good).any() and agree[good].all() and gain.sum()>=2
    s = dict(protocol=_hash(PLAN),data=_hash(OUT),eligible=d['index'].tolist(),
             reliable=d['index'][good].tolist(),truncated=d['index'][d['length']<5].tolist(),
             error=float(d['error'][good].max()),tail=float(d['tail'][good].max()),
             extra=d['index'][gain].tolist(),advance=bool(ok),cpu=process_time()-begin)
    print(s)
    _write(SUMMARY,s)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
