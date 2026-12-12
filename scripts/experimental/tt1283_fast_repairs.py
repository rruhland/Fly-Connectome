"""How much authority remains after six ordinary actions? Independent practice at a fixed observation."""
import sys
from pathlib import Path
from time import process_time
import numpy as np
from . import tt1281_pooled_drives as field
from .tt4_transfer_trial import _hash,_read,_write

P = field.P
ROOT = Path('artifacts/tt1283_fast_repairs')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),field.PLAN,field.ROOT/'summary.json',P.PLAN,P.DATA,P.ROOT/'summary.json',
             Path(field.__file__),Path(P.V.__file__),Path(P.V.C.__file__),Path(P.__file__)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        seed=12831212,method='All 44 TT1280 cuts after six issued controls. Score '
        'uncorrected early commitment. Give every miss of the normal controller '
        'the same TT951 local feedback teacher budget. Start at its public '
        'early drive and test 8 perturbations of the selected correction. '
        'No earlier control changes. Each fault receives its own separate '
        'teaching fit. No inference of deployment performance. Compare TT1245 '
        'outcomes where both saw the same TT1189 fault. Training-only records.',
        gate='Treat six controls as a useful decision point if >= half of '
        'misses are recoverable with >=6 of 8 perturbations also legal. '
        'If not, investigate earlier intervention.'))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    env = P.cache._env(a)
    m = P.T.motor('prior')
    rows = []
    t = process_time()
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,c) in enumerate(P.load(m)):
            c.restore(a)
            d = field.cue(m,r['onset'],r['x'])
            with P.V.referee(r['latch']):
                ok,_,_ = P.V.C.teacher(env,d[None],c.args)
                row = dict(index=i,panel=r['panel'],launch=r['launch'],paid=r['paid'],
                           early=bool(ok[0]),x=r['x'])
                if not r['paid']:
                    f = ROOT/f'case-{i:02}.json.gz'
                    if not f.exists():
                        z = P.V.C.learn(env,d,c.args,np.random.default_rng(p['seed']+i))
                        _write(f,dict(protocol=_hash(PLAN),drive=d.tolist(),lesson=z))
                    src = _read(f)
                    assert src['protocol']==_hash(PLAN) and src['drive']==d.tolist()
                    z = src['lesson']
                    row.update(legal=z['legal'],repeats=z['repeats'],digest=_hash(f),
                               robust=z['legal'] and z['repeats']>=6)
                    print(i,r['panel'],r['launch'],z['legal'],z['repeats'],round(process_time()-t,1),flush=True)
            rows.append(row)
    stats = {k:sum(bool(r.get(k)) for r in rows) for k in ('paid','early','legal','robust')}
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=stats))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
