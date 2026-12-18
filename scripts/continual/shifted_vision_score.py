"""CL574. Check nominal consistency and grade new optical predictions."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shifted_vision as run, phase_cost as old
from .shifted_vision import ROOT,IDS,worker,digest,teacher


def report():
    start = process_time()
    sys.setrecursionlimit(6000)
    label = old.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),label}
    truth = worker._read(label)['rows']
    cpu = 0.
    rows = []
    for slot,uid in enumerate(IDS):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        data = worker._read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        p,cue,record = run.source(uid,files)
        assert data['id']==uid
        original = data['rows'][0]
        labels, = [r for r in truth if r['id']==uid and r['leg']==p['offers']-1]
        np.testing.assert_allclose([r['truth'][1] for r in data['rows'][:3]],labels['z'][0],atol=1.e-9,rtol=0.)
        base = run.read(original['seq'])
        for r,shift,paid in zip(data['rows'],teacher.CHECKS,record['confirm'],strict=True):
            assert shift==r['dz'] and paid==r['paid']
            np.testing.assert_array_equal(r['seq'][0],p['obs'][cue][1])
            est = run.read(r['seq'])
            z = r['truth'][1]
            delta = z-original['truth'][1]
            item = dict(id=uid,mm=shift*1000,paid=paid,visible=est is not None,
                        height=z,delta=1000*delta,contact=r['contact'])
            if est is not None:
                item.update(error=1000*abs(z-est['height']),read=est['read'],
                     instant=1000*abs(z-est['initial']),
                     lead=None if r['contact'] is None else r['contact']-est['read'])
            if base is not None:
                item.update(fixed=1000*abs(z-base['height']),
                    correct=bool(est is not None and (est['height']-base['height'])*delta>0))
            rows.append(item)
    test = [r for r in rows if r['mm']]
    changes = [r for r in test if abs(r['delta'])>=10]
    leads = [r.get('lead',-1.) for r in rows if r['contact'] is not None]
    ok = sum(r.get('error',np.inf)<10 for r in test)
    signs = sum(r.get('correct',False) for r in changes)
    stats = {k:float(np.median([r[k] for r in test if k in r])) for k in ('error','instant','fixed')}
    passed = bool(changes and ok>=.8*len(test) and signs>=.8*len(changes) and min(leads)>=6 and
                  stats['error']<stats['fixed'])
    cpu += process_time()-start
    result = dict(passed=passed,n=len(test),under10=ok,changes=len(changes),signs=signs,
        median=stats,contacts=len(leads),min_ticks=min(leads),cpu=cpu)
    print(result)
    worker._write(ROOT/'results.json',dict(result,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
