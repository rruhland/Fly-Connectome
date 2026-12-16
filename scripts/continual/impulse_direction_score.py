"""Reissue direct commands and score the referee's post-contact velocity change."""
from pathlib import Path
import numpy as np
from . import impulse_direction_trials as test,impulse_direction as skill
from .impulse_direction_trials import ROOT,digest,_read,_write


def result(row):
    events = row['trial']['events']
    verified = [v[0] for v in row['proof']['verified']]
    assert verified==[e['index'] for e in events if e['kind']=='bounce']
    if not verified or verified[0]!=1:
        return dict(error=180.,correct=False,angle=None)
    contact = next(e for e in events if e['kind']=='contact')
    rise = next(e for e in events if e['kind']=='bounce')
    assert rise['launch_vz']==row['velocity'][0][2]
    jump = np.subtract(row['velocity'][0],contact['incoming'])
    a = float(np.arctan2(jump[0],jump[2]))
    delta = abs(a-.055*row['sign'])
    return dict(angle=a,correct=bool(a*row['sign']>0 and jump[2]>0),
                error=float(np.degrees(min(delta,2*np.pi-delta))))


def summarize(rows):
    stats = {}
    for role in skill.ROLES:
        g = [r for r in rows if r['role']==role]
        stats[role] = dict(error=float(np.mean([r['error'] for r in g])),
            pairs=sum(all(r['correct'] for r in g if r['seed']==seed) for seed in {r['seed'] for r in g}),
            signed=sum(r['correct'] for r in g),first=sum(r['angle'] is not None for r in g))
    return stats


def decisions(panels):
    def better(p,k):
        return p['all']['pairs']>p[k]['pairs'] or p['all']['error']<=.8*p[k]['error']
    return dict(direction=all(p['all']['pairs']>=3 and all(p['all']['error']<=.5*p[k]['error']
                for k in ('none','reverse')) for p in panels),
                precision=all(p['all']['error']<=.8*p['sign']['error'] for p in panels),
                wins=all(better(p,'faults') for p in panels),faults=all(better(p,'wins') for p in panels))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__)}
    rows,practice = [],[]
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        arm = body.Arm()
        angles,counts = test.learn(arm,slot)
        assert angles==d['angles'] and counts==d['counts']
        practice.append(dict(angles=angles,counts=counts))
        cpu += d['cpu']
        for r in d['rows']:
            t,k,s = r['trial'],r['role'],r['sign']
            assert t['seed']==test.SEED+2*slot+r['profile']
            assert all(t['physics'][key]==v for key,v in test.w.PROFILES[r['profile']].items())
            assert t['ticks']==test.CAP or t['reason']
            assert t['score']==len(r['proof']['verified']) and r['proof']['blade_gripper_m']>0
            for h,u in zip(r['history'],t['actions'],strict=True):
                cmd = test.issue(arm,angles[k],np.asarray(d['stride']),test.direction(s),h)
                np.testing.assert_array_equal(np.r_[cmd,0.],u)
            rows.append(dict(slot=slot,profile=r['profile'],seed=t['seed'],role=k,sign=s,
                             ticks=t['ticks'],**result(r)))
    assert len(rows)==len({(r['seed'],r['role'],r['sign']) for r in rows})==128
    panels = [summarize([r for r in rows if r['profile']==p]) for p in range(2)]
    return dict(rows=rows,practice=practice,panels=panels,total=summarize(rows),passed=decisions(panels),
                cpu=cpu,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['passed'],d['cpu'])
    for k,v in d['total'].items():
        print(k,v,[round(p[k]['error'],2) for p in d['panels']])
