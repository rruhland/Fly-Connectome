"""Independent historical replication of the fixed direct feedback result."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from . import tt709_parallel_course as S, tt708_report as R, tt615_fresh_transfer as V
from .tt4_transfer_trial import _read,_write,_hash

M,T,A = S.M,S.T,S.A
ROOT = Path('artifacts/tt710_drive_replication')
PLAN = ROOT/'protocol.json'


def stock(mode,i,role):
    return V.path('stock',i)


def ids(deck):
    return set(deck['continuation_ids']) | {r['id'] for r in deck['assessment']}


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    deck = V.check()['deck']
    with M.context():
        first = S.check()['deck']
    prior = M.ROOT/'summary.json'
    assert _read(prior)['gates']==dict(carry=False,drive=True)
    a = M.F.check()
    b = _read(M.F.B.INDEX)['rows']
    exclude = ids(first) | {g['id'] for g in a['games']}
    exclude.update(b[i][k] for i in a['use'] for k in ('id','parent'))
    exclude.update(r['case'][k] for r in M.D.prior.records('practice') for k in ('id','parent'))
    assert not ids(deck).intersection(exclude)
    files = [Path(__file__),Path(S.__file__),Path(R.__file__),Path(M.__file__),Path(T.__file__),
             prior,M.PLAN,M.BANK,V.PLAN,*[stock(None,i,None) for i in range(24)]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},deck=deck,
        method='TT615 historical 24 complete starts, with native TT478, fixed TT708 drive and original '
        'TT553 controls. No learning, tuning, substitution or fresh qualification. Same TT709 scheduling '
        'with four independent shards. Check first receipts, commands, streak boundaries and reply counts.',
        gate='Require higher median and total with no more immediate faults for replication. Report failures '
        'by exposure. Consider any 100 a diagnostic only. Use this as a motor baseline, never as an online result.'))


def report():
    p = T.check()
    results = {}
    for role in ('stock','drive'):
        z = R.audit.study(role,p)
        if role=='drive':
            z['behavior'] = R.behavior(M.Model(np.load(M.BANK)),role)
            assert z['behavior']['drive']==z['behavior']['decisions']
        results[role] = z
        print(role,{k:z[k] for k in ('scores','median','total','zeros','answers','cpu')})
    a,b = results['drive'],results['stock']
    pair = R.audit.compare(a,b)
    assert pair['matched_first']==24
    advance = a['median']>b['median'] and a['total']>b['total'] and a['zeros']<=b['zeros']
    print(pair,advance)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=results,pair=pair,advance=advance))


def context():
    return patch.multiple(T,ROOT=ROOT,PLAN=PLAN,old=SimpleNamespace(path=stock))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with M.context(),context(),patch.object(S,'PLAN',PLAN):
            if cmd=='report':
                report()
            else:
                assert cmd in ('0','1','2','3')
                S.run(cmd)
