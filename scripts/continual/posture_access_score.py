"""Check all recorded CL337 candidate contacts against the optical model."""
from pathlib import Path
import numpy as np
from . import posture_access as job
from .posture_access import ROOT,STARTS,motor,optics,warning,digest,_read,_write


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__)}
    arm,actor = body.Arm(),motor.Motor(False)
    with np.load(optics.gap.DATA) as z:
        shift = z['shift']
    cpu = 0.
    rows = []
    later = [v for v in warning.histories(files) if v[1]]
    for slot in range(4):
        src = ROOT/f'case-{slot}.json'
        files.add(src)
        d = _read(src)
        assert all(digest(f)==h for f,h in d['pins'].items())
        cpu += d['cpu']
        for row,(group,leg,p,r) in zip(d['rows'],later[slot::4],strict=True):
            assert (group,leg,p['card']['id'])==(row['group'],row['leg'],row['id'])
            _,x,q,ref = p['obs'][r['tick']]
            f = warning.request(actor,arm,dict(x=x,q=q,ref=ref),r)[1]
            t0,t1 = 60*motor.path.project(f,np.array([-1.38,-1.9]))[2]
            origins = dict(actual=np.array(q),ready=np.array(p['obs'][0][2]),free=None)
            for k,origin in origins.items():
                choices = row['solutions'][k]
                assert len({(v['side'],v['face']) for v in choices})==4
                for v in choices:
                    assert t0<=v['clock']<=t1
                    assert np.all(v['pose']>=actor.limits[1,:5]) and np.all(v['pose']<=actor.limits[2,:5])
                    assert job.residual(np.r_[v['pose'],v['clock']],arm,shift,f,v['side'],v['face'],
                                        origin,summary=True)==v
            rows.append(dict(id=row['id'],leg=leg,hit=row['hit'],legal=row['legal'],
                         ok={k:any(v['ok'] for v in row['solutions'][k]) for k in STARTS}))
    def count(group):
        return dict(n=len(group),**{k:sum(r['ok'][k] for r in group) for k in STARTS})
    summary = dict(legal=count([r for r in rows if r['legal']]),miss=count([r for r in rows if not r['hit']]),
                   fault=count([r for r in rows if r['hit'] and not r['legal']]))
    return dict(rows=rows,cpu=cpu,summary=summary,
               pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['summary'])
