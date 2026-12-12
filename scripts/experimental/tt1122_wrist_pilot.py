"""Historical TT1051/52 development grades and a paired two-return live pilot."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt1120_wrist_audit as A, tt1121_wrist_rebound as R
from .tt4_transfer_trial import _hash, _read, _write

C, L = A.C, A.L
ROOT = Path('artifacts/tt1122_wrist_pilot')
PLAN = ROOT/'protocol.json'
LIVE = ROOT/'live.json.gz'
GRADES = ROOT/'matched.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = [Path(__file__), Path(R.__file__), Path(A.__file__), Path(L.__file__), A.RECORDS, A.PLAN,
            C.OPTIC, C.START, L.PLAN, L.player.DEFAULT, A.SOURCE]
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in pins},
        method='Development only. Score the TT1121 optical change and original wrist on '
        'the same TT1120 sight records, then repeat TT1052 wrist live using the changed '
        'sensor. Paired starts, normal 60 Hz arm control and 30 Hz wrist, two returns '
        'or point end, TT937 scoreboard learning across all six. No external views. '
        'Only the TT37 optical rebound prior and TT1051 orientation carry across tasks.',
        gate='Advance to the TT1054 historical pilot if at least 9 legal returns, '
        'at least five successful openings and lower 90p velocity error in live play.'))


def checked():
    for plan in [PLAN,A.PLAN,C.PLAN,L.PLAN]:
        assert all(_hash(Path(k))==v for k,v in _read(plan)['pins'].items())


def evaluate(game):
    sensor = R.Arc()
    out = []
    for row in game['grade']:
        t = row['t']
        if not t%2:
            sensor.update(t/60,*A.unpack(game['packets'][t//2]))
        old = row['estimates']['wrist']
        new = sensor.read(t/60,None if old is None else np.array(old))
        out.append(dict(estimates=dict(wrist=old,rebound=None if new is None else new.tolist()),
                        evaluation=row['evaluation']))
    return out


def matched():
    runs = _read(A.RECORDS)['runs']
    p = _read(A.PLAN)
    results = {k:C.evaluate([row for i in p[k] for row in evaluate(runs[i])])
               for k in ['calibration','audit','live']}
    _write(GRADES,dict(protocol=_hash(PLAN),results=results))
    print(results,flush=True)


def run(core):
    checked()
    matched()
    rows = []
    with C.world(core) as env, patch.object(L,'WristOnly',R.WristRebound):
        agent = L.player.OnlinePlayer()
        memory = C.eye.Registration(_read(C.START))
        for i in _read(L.PLAN)['test']:
            r = L.live(env,'wrist',i,agent,memory)
            print(i,r['score'],r['awards'],r['stats'],flush=True)
            rows.append(r)
            _write(LIVE,dict(protocol=_hash(PLAN),records=rows,registration=memory.checkpoint()))
    assert memory.checkpoint()==_read(C.START)
    report()


def report():
    checked()
    results = {}
    for name,f in (('stock',A.SOURCE),('rebound',LIVE)):
        data = _read(f)
        assert data['protocol']==_hash(L.PLAN if name=='stock' else PLAN)
        records = data['records']
        assert [r['index'] for r in records]==_read(L.PLAN)['test']
        scores = [r['score'] for r in records]
        results[name] = dict(scores=scores,total=sum(scores),openings=sum(v>0 for v in scores),
            stats=C.evaluate([row for r in records for row in r['trace']])['wrist'], file=_hash(f))
    a,b = results['rebound'],results['stock']
    advance = (a['total']>=9 and a['openings']>=5 and
               a['stats']['velocity_mps'][1] < b['stats']['velocity_mps'][1])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),matched=_hash(GRADES),
                                    results=results,advance=advance))
    print(results,advance,flush=True)


if __name__=='__main__':
    arg = ArgumentParser()
    arg.add_argument('stage',choices=('design','run','report'))
    arg.add_argument('--core', type=int,default=1)
    opts = arg.parse_args()
    if opts.stage=='run':
        run(opts.core)
    else:
        globals()[opts.stage]()
