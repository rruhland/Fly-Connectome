"""Reissue every CL343 control and check archived frozen movements and scores."""
from pathlib import Path
import numpy as np
from . import phase_drive_probe as job
from .phase_drive_probe import ROLES,ROOT,_read,_write,digest


def stats(rows,i):
    choices = [r['results'][i] for r in rows]
    hit = [v for v in choices if v['hit']]
    y = np.array([bool(v['side']) for v in choices])
    groups = np.array([r['panel'] for r in rows])
    old = np.array([bool(r['results'][0]['side']) for r in rows])
    return dict(contact=len(hit),legal=int(y.sum()),stable=sum(v['stable'] for v in choices),
            target=sum(v['side']==r['sign'] for r,v in zip(rows,choices,strict=True)),
            groups=[int(y[groups==p].sum()) for p in range(3)],
            saved=int((y&~old).sum()),lost=int((old&~y).sum()),
            median={k:float(np.median([v[k] for v in hit])) for k in ('speed','angle','radial')})


def evaluate(rows):
    result = {role:stats(rows,i) for i,role in enumerate(ROLES)}
    baseline,change = result['original'],result['combined']
    advance = (change['legal']>=baseline['legal']+4 and
               change['legal']>max(result['lag']['legal'],result['drive']['legal'])
               and change['stable']>=baseline['stable']
               and sum(a>b for a,b in zip(change['groups'],baseline['groups'],strict=True))>=2)
    pairs = [r['results'][-2:] for r in rows if all(a['hit'] for a in r['results'][-2:])]
    shift = {k:float(np.median([a[k]-b[k] for a,b in pairs])) for k in ('speed','angle','radial','tick')}
    pulse = (shift['speed']>=.08 and result['positive']['legal']>=result['negative']['legal']+4 and
             result['positive']['legal']>=baseline['legal'])
    return dict(stats=result,advance=advance,pulse=pulse,paired=len(pairs),shift=shift)


def report():
    from scripts.experimental import tt1065_rotary_transfer as kine
    files = {Path(__file__),Path(job.__file__)}
    actor,arm = job.motor.Motor(False),kine.Arm()
    original = {}
    for j in range(2):
        src = job.earlier.ROOT/f'case-{j}.json.gz'
        files.add(src)
        d = _read(src)
        assert d['mode']=='regular'
        for r in d['rows']:
            original[r['launch'],d['sign']] = r
    assert len(original)==80
    rows = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        for r in d['rows']:
            old = original.pop((r['launch'],r['sign']))
            j = job.actor.ROLES.index('reset')
            assert old['panel']==r['panel'] and r['h']==old['h']
            u,clock = job.actions(actor,arm,r['h'],r['sign'])
            assert clock==r['clock']
            np.testing.assert_array_equal(u,r['u'])
            np.testing.assert_array_equal(u[0],old['u'][old['index'][j]])
            assert np.max(abs(u))<=.8
            v = r['results'][0]
            assert [v[k] for k in ('hit','side','stable')]==[old[k][j] for k in ('hit','sides','stable')]
            rows.append(r)
    assert not original
    return dict(**evaluate(rows),cpu=cpu,branches=sum(r['branches'] for r in rows),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['advance'],d['pulse'],d['paired'],d['shift'])
    for k,v in d['stats'].items():
        print(k,v)
