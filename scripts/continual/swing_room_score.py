"""CL347. Verify the physical effect of freeing the approach."""
from pathlib import Path
import numpy as np
from . import swing_room as study,local_effects_score as prior
from .swing_room import job,ROOT,ROLES,_read,_write,digest


def assess(rows,j):
    score = prior.stats(rows,j)
    short = [r for r in rows if r['short']]
    def changes(k):
        a = [r['outcomes'][j][k]-r['outcomes'][0][k] for r in short if r['outcomes'][j]['hit']]
        return float(np.median(a)) if a else None
    stable = [r for r in short if r['outcomes'][j]['stable']]
    score.update(short_stable=[sum(r['panel']==i for r in stable) for i in (0,1)],
           short_speed=changes('speed'),short_vertical=changes('vertical'),short_forward=changes('forward'),
           short_contact=sum(r['outcomes'][j]['hit'] for r in short))
    return score


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(study.__file__),Path(prior.__file__),job.ROOT/'results.json'}
    a,arm,shift = job.motor.Motor(False),body.Arm(),job.load_shift()
    cpu = 0.
    rows = []
    for slot in range(4):
        paths = [root/f'case-{slot}.json.gz' for root in (ROOT,job.ROOT)]
        files.update(paths)
        d,old = map(_read,paths)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        for r,b,(s,p,t,j,req,h) in zip(d['rows'],old['rows'],job.source.cases(slot,files),strict=True):
            assert (r['id'],r['leg'],r['clock'],r['sign'])==(p['card']['id'],j,req['clock'],req['sign'])
            g = study.requests(a,arm,shift,h,req)
            u = study.commands(a,h,g)
            np.testing.assert_array_equal(u,r['u'])
            np.testing.assert_array_equal(u[0],b['u'][0])
            assert b['outcomes'][0]==r['outcomes'][0]
            assert np.max(abs(u))<=.8
            short = not r['outcomes'][0]['side'] and p['terminal']['reason']=='own_half'
            rows.append(dict(r,panel=slot//2,short=short,blocked=bool(g[-1].any())))
    assert len(rows)==70
    scores = {k:assess(rows,j) for j,k in enumerate(ROLES)}
    b,v = scores['base'],scores['room']
    advance = (v['legal']>=b['legal']+3 and all(x>y for x,y in zip(v['groups'],b['groups'],strict=True))
               and v['stable']>=b['stable'] and v['legal']>max(scores[k]['legal'] for k in ('reverse','raw')))
    learn = (sum(v['short_stable'])>=6 and min(v['short_stable'])>=2 and v['short_speed']>=.10)
    return dict(scores=scores,advance=advance,learn=learn,blocked=sum(r['blocked'] for r in rows),
           blocked_short=sum(r['blocked'] and r['short'] for r in rows),
           cpu=cpu,branches=sum(r['branches'] for r in rows),
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k not in ('pins','scores')})
    for k,v in d['scores'].items():
        print(k,v['hit'],v['legal'],v['groups'],v['first'],v['stable'],v['saved'],v['displaced'],
              v['short_stable'],v['short_speed'])
