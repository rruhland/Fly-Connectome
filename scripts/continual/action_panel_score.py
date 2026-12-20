"""CL657. Certify control reissue and possible gains independent of selection."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import bridge_score as audit,action_panel as job
from .action_panel import prior,ROOT,ROLES,later
from .bridge_score import worker,pins,digest,engine,cuts


def summarize(rows):
    a = np.array([r['awards'] for r in rows])
    ix = np.arange(len(a))
    j = np.array([int(r['key'][-1])+2 for r in rows])
    before = a[ix,j]
    stable = a[:,1:].all(2)
    wins = a[:,1:,0]
    return dict(n=len(a),original=int(before[:,0].sum()),original_stable=int(before.all(1).sum()),
        possible=int(wins.any(1).sum()),stable=int(stable.any(1).sum()),
        rescued=int((~before[:,0]&stable.any(1)).sum()),
        split=int((wins.any(1)&~wins.all(1)).sum()),by_policy=audit.stats(rows,ROLES))


def report():
    start = process_time()
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(job.__file__),Path(audit.__file__),engine.motor.BANK,
             ROOT/'PROTOCOL.md',prior.ROOT/'results.json'}
    train,limits = worker.training(files),engine.motor.Motor(False).limits[:,:5]
    model = job.Readout(files,limits)
    ids = {r['id'] for r in job.bridge.load(files)}
    panels = [[],[],[]]
    cpu = 0.
    for k in range(8):
        slot = k%4
        path = ROOT/('practice' if k<4 else 'later')/f'case-{slot}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(f)==v for f,v in d['pins'].items())
        cpu += d['cpu']
        if k<4:
            old = prior.ROOT/f'case-{slot}.json.gz'
            files.add(old)
            previous = worker._read(old)
            assert all(digest(f)==v for f,v in previous['pins'].items())
            assert len(previous['rows'])==len(d['rows'])
        source = cuts if k<4 else later
        for i,(r,case) in enumerate(zip(d['rows'],source.cases(slot,files),strict=True)):
            assert r['slot']==slot and r['id'] not in ids
            if k<4:
                p = previous['rows'][i]
                assert p['key']==r['key']
                j = int(r['key'][-1])+2
                for name in ('awards','steps','u','q'):
                    np.testing.assert_array_equal([r[name][z] for z in (0,j,j+3)],[p[name][z] for z in (0,2,3)])
            panels[0 if k<4 else 1+slot//2].append(audit.check(r,case,train,limits,model))
    launches = set()
    for rows in panels:
        rows.sort(key=lambda r:(r['game'],r['leg']))
        assert len({(r['game'],r['leg']) for r in rows})==len(rows)
        assert set(r['game'] for r in rows)==set(range(24))
        keys = {r['id'] for r in rows}
        assert launches.isdisjoint(keys)
        launches.update(keys)
    assert len(panels[0])==93 and sum(map(len,panels[1:]))==188
    stats = [summarize(p) for p in panels]
    passed = all(d['rescued']>=n for d,n in zip(stats,(5,3,3)))
    for d in stats:
        print({k:v for k,v in d.items() if k!='by_policy'})
    print(passed)
    worker._write(ROOT/'results.json',dict(panels=panels,stats=stats,passed=passed,cpu=cpu+process_time()-start,
                                            pins=pins(files)))


if __name__=='__main__':
    report()
