"""Repeat the four-control check under TT1105 per-substep joint limits."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import tt1100_early_rehearsal as E, tt1105_replay_physics as V
from .tt4_transfer_trial import _read, _write, _hash

ROOT = E.ROOT
PLAN = ROOT/'limits-protocol.json'


def design():
    assert not PLAN.exists()
    files = [Path(__file__),Path(E.__file__),E.PLAN,ROOT/'trace-summary.json',
             Path(V.__file__),Path(V.J.__file__),V.PLAN,V.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Repeat TT1100 with the TT1105 corrected referee for joint saturation '
        'and ongoing table contact. Reconstruct all public +10 body inputs after '
        'issuing the raw untruncated drive. Identify reliable traces using only '
        'body errors. Preserve the original TT1100 gate including the teacher test.'))


def training(m):
    keys = E.A.featuresources()
    for i,cut,p,hint,paid in E.training(m):
        (f,j,k),launch = keys[i]
        pt = _read(Path(f))['points'][j]
        touching = V.table_contact(pt['events'],pt['windows'][k]['t']+6)
        yield i,cut,p,hint,paid,touching


def run():
    for f in (PLAN,E.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    begin = process_time()
    a,m = E.X.F._world(0),E.Y.motor('early')
    rows = []
    with E.Y.course(a),E.Y.G.S.C.NEAR.local.partner.enabled([]):
        sim = E.X.F._env(a).engine.predict
        for i,cut,p,hint,paid,touching in training(m):
            cut.restore(a)
            with V.referee(touching):
                old,new,e = E.trials(sim,cut.args,m,p,np.stack([np.zeros_like(hint),hint]))
            tail = np.max(abs(new['drive'][0]-p['raw']))
            rows.append(dict(index=i,cue=p['cue'],paid=paid,raw=p['raw'],delta=hint,
                             error=e[0],tail=tail,fixed=old['legal'],updated=new['legal']))
            print(i,e[0],tail,old['legal'],new['legal'],flush=True)
    d = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    good = d['error']<1e-11
    agree = (d['paid']==d['fixed'][:,0])&(d['paid']==d['updated'][:,0])
    gain = good&~d['paid']&d['updated'][:,1]
    np.savez_compressed(E.OUT,**d,reliable=good)
    ok = good.all() and agree.all() and gain.sum()>=2
    s = dict(protocol=_hash(PLAN),data=_hash(E.OUT),eligible=d['index'].tolist(),
             reliable=d['index'][good].tolist(),error=float(d['error'].max()),tail=float(d['tail'].max()),
             extra=d['index'][gain].tolist(),advance=bool(ok),cpu=process_time()-begin)
    print(s)
    _write(ROOT/'summary.json',s)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
