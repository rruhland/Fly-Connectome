"""Matched movement tables on complete opening panels, including previous successes."""
from multiprocessing import get_context
from pathlib import Path
from time import process_time
import sys

import numpy as np
from . import tt720_opening_authority as U
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

M,T,J,H,E = U.M,U.T,U.O,U.T.H,U.E
ROOT = Path('artifacts/tt724_opening_lessons')
PLAN = ROOT/'protocol.json'
PANELS = ('initial','practice','transfer')


def records(role):
    if role=='initial':
        for i in range(48):
            v = _read(J.path(i))
            _,pt = J.opening(i)
            yield v,pt,v['base']['legal']
    else:
        rows,meta = H.collect(role)
        assert meta['files']==_read(H.ROOT/'summary.json')['results'][role]['files']
        for v in rows:
            if v['first']:
                c = v['case']
                yield v,_read(Path(c['origin']))['points'][c['point']],c['paid']


def material(role):
    for v,pt,paid in records(role):
        t = v['onset']
        assert v['prefix']==digest_json(pt['actions'][:t+10])
        h = v['history'][:25]
        commands = pt['actions'][t:t+10]
        assert len(commands)==10 and len(h)==25
        yield dict(arrival=v['case']['arrival'],parent=v['case']['parent'],id=v['case']['id'],
                   paid=paid,h=h,commands=commands)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    U.check()
    a = U.ROOT/'summary.json'
    assert _read(a)['summary']['early']
    files = [Path(__file__),Path(U.__file__),Path(U.R.__file__),Path(H.__file__),a,U.PLAN,
             H.PLAN,H.ROOT/'summary.json',M.F.MODEL,E.F.CPP]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='All 48 TT719 and 48 TT712 first openings, in that order. Cross unchanged approach '
        'and 16 signed TT720 modifications. Hold TT655 finish fixed. Use public TT670 observation '
        'model and issued stock approach. Validate reproduction of prior 10 misses and all 48 TT719 '
        'baseline labels. Keep profit and cost on all previous successes. No hidden state features. '
        'Evaluate learned early decisions using only first cue and preceding history in separate study.',
        gate='Require unchanged rehearsal to match >=90% actual labels in each 48, at least half '
        'the modeled faults rescuable on each, and >=12 informative arrivals on each for learning. '
        'This is a model-based capacity check, not live qualification.'))


def check():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())


def evaluate(h,commands,shifts,actor):
    stride,lo,hi = M.D.prior.limits()
    k = M.D.E.T.J.key(h[24]['x'],h[24]['q'],h[24]['ref'],h[23]['q'])
    drive = actor.opt.predict(k[:6])[-50:].reshape(1,10,5)
    out = []
    for d in shifts:
        def command(j,*args):
            return np.r_[np.clip(commands[j,:5]+d[j],-.8,.8),commands[j,5]]
        q,prev,ref = U.R.prepare(T.grader,h,(stride,lo,hi),command)
        grade = E.grade(T.grader,drive,actor.gain,q,prev,ref,stride)
        out.append(grade[0].tolist())
    return out


def worker(r):
    start = process_time()
    shifts = np.concatenate([np.zeros((1,10,5)),U.probes()])
    results = evaluate(r['h'],np.array(r['commands']),shifts,U.actor)
    return dict(arrival=r['arrival'],paid=r['paid'],grades=results,cpu=process_time()-start)


def summary(rows):
    ok = np.array([r['grades'] for r in rows])[:,:,1].astype(bool)
    paid = np.array([r['paid'] for r in rows])
    repairs = int(sum(~ok[:,0]&ok.any(1)))
    mixed = int(sum(ok.any(1)&~ok.all(1)))
    correct = int(sum(paid==ok[:,0]))
    return dict(n=len(rows),legal=ok.sum(0).tolist(),actual=int(sum(paid)),correct=correct,
                save=repairs,mixed=mixed,ceiling=int(sum(ok.any(1))),
                advance=bool(correct>=.9*len(rows) and 2*repairs>=sum(~ok[:,0]) and mixed>=12))


def run():
    check()
    data = {k:list(material(k)) for k in PANELS}
    assert [len(x) for x in data.values()]==[48,24,24]
    assert len({v['arrival'] for items in data.values() for v in items})==96
    old = _read(U.ROOT/'summary.json')['rows']
    E.F.compiled()
    with get_context('fork').Pool(4,initializer=U.init) as pool:
        tables = {k:pool.map(worker,v,chunksize=2) for k,v in data.items()}
    for a,b in zip(old,tables['initial'],strict=True):
        assert a['arrival']==b['arrival']
        np.testing.assert_allclose(a['base'],b['grades'][0],atol=1.e-9,rtol=0.)
        if not b['paid']:
            np.testing.assert_allclose(np.array(a['early_and_both'])[:,0],b['grades'][1:],atol=1.e-9,rtol=0.)
    stats = [summary(tables['initial']),summary(tables['practice']+tables['transfer'])]
    cpu = sum(v['cpu'] for group in tables.values() for v in group)
    print(stats,cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),tables=tables,stats=stats,cpu=cpu,
                                     advance=all(v['advance'] for v in stats)))


if __name__=='__main__':
    design() if sys.argv[1]=='design' else run()
