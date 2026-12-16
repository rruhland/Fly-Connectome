"""CL313. Rebuild physical interventions and count conditional changes."""
from pathlib import Path
import numpy as np
from . import game_contrast as job
from .game_contrast import game,ROOT,ROLES,motor,digest,_read,_write


def summary(rows):
    sides = np.array([[t['side'] for t in r['trials']] for r in rows])
    hit = np.array([[t['hit'] for t in r['trials']] for r in rows])
    legal = sides!=0
    good = sides==np.array([r['request']['sign'] for r in rows])[:,None]
    def diff(mask,i):
        return [int(np.sum(mask[:,a]&~mask[:,b])) for a,b in ((i,0),(0,i))]
    result = {k:dict(contact=int(hit[:,i].sum()),legal=int(legal[:,i].sum()),
                target=int(good[:,i].sum()),legal_diff=diff(legal,i),target_diff=diff(good,i))
              for i,k in enumerate(ROLES)}
    keep = [k for k,v in result.items() if v['legal_diff'][1]<=1 and
            v['legal']>=result['actual']['legal']+2]
    return dict(stats=result,keep=keep,any_legal=int(legal.any(1).sum()),any_target=int(good.any(1).sum()))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    actor,arm = motor.Motor(False),body.Arm()
    files = {Path(__file__),Path(job.__file__)}
    rows = []
    cpu = 0.
    saturation = []
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        cpu += d['cpu']
        assert all(digest(k)==v for k,v in d['pins'].items())
        games = _read(game.ROOT/f'live-{slot//2}.json.gz')['games'][slot%2::2]
        cases = [(g,i,r) for g in games for i,r in enumerate(g['requests'])]
        for (g,i,r),a in zip(cases,d['rows'],strict=True):
            p, = g['points']
            assert r==a['request'] and i==a['leg'] and p['card']['id']==a['launch']
            cue = r['tick']
            for role,t in zip(ROLES,a['trials'],strict=True):
                h = t['h']
                assert t['role']==role and p['obs'][cue][1]==h['x']
                if role!='recover' or not i:
                    assert p['obs'][cue][2:]==[h['q'],h['ref']]
                u = job.request(actor,arm,h,r,role)
                np.testing.assert_array_equal(u,t['u'])
                won = next((e for e in t['events'] if e['kind']=='legal_return' and e['side']==1),None)
                assert (0 if not won else 1 if won['location'][0]>=0 else -1)==t['side']
                assert t['hit']==any(e['kind']=='contact' and e['side']==1 for e in t['events'])
            actual = a['trials'][0]
            assert bool(actual['side'])==(i<g['returns'])
            x = np.array(actual['u'])[:round(r['clock'])]
            saturation.append(dict(id=a['launch'],leg=i,hit=actual['hit'],legal=bool(actual['side']),
                            ticks=int((abs(x)>.799).sum(0).max())))
            rows.append(a)
    assert len(rows)==17
    return dict(cpu=cpu,first=summary([r for r in rows if not r['leg']]),
              later=summary([r for r in rows if r['leg']]),saturation=saturation,
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'])
    for stage in ('first','later'):
        d = r[stage]
        print(stage,d['keep'],d['any_legal'],d['any_target'])
        for k,v in d['stats'].items():
            print(k,*v.values())
