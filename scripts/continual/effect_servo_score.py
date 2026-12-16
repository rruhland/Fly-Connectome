"""CL320. Causal command check, matched controls and saved versus displaced wins."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import continual_arrival_score as baseline
from .effect_servo_trials import ROOT,runner,dependencies,actor,motor,digest,_read,_write,calibration,base


def report():
    from scripts.experimental import tt1065_rotary_transfer as kine
    arm,player = kine.Arm(),motor.Motor(False)
    files = dependencies()|{Path(__file__),Path(baseline.__file__)}
    inputs = [(p,r,t) for p,s,r,_,t in base.source.inputs(files)]
    assert len(inputs)==len({r['launch'] for _,r,_ in inputs})==40
    with np.load(calibration.DATA) as z:
        shift = z['shift']
    rows = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        prior = runner.ROOT/path.name
        files.update([path,prior])
        d,old = _read(path),_read(prior)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        mode,sign = d['mode'],d['sign']
        assert (mode,sign)==(('regular','muted')[slot//2],(-1,1)[slot%2])
        for p in range(3):
            streams = [actor.Stream(k) for k in actor.ROLES]
            archive = [(r,t) for panel,r,t in inputs if panel==p]
            group,earlier = [[r for r in src['rows'] if r['panel']==p] for src in (d,old)]
            assert len(group)==(15,13,12)[p]
            for n,(r,a,(w,t)) in enumerate(zip(group,earlier,archive,strict=True)):
                assert r['h']==w['h'] and r['launch']==w['launch']==a['launch']
                u,f,x = actor.commands(player,arm,r['h'],streams,sign,shift)
                np.testing.assert_array_equal(u,np.asarray(r['u'])[r['index']])
                for k in ('empirical','reset'):
                    i,j = actor.ROLES.index(k),actor.prior.ROLES.index(k)
                    np.testing.assert_array_equal(u[i],a['u'][a['index'][j]])
                    assert all(r[l][i]==a[l][j] for l in ('sides','hit','stable'))
                tick,label = motor.cam.measurement(t[mode])
                assert tick==r['tick'] and (r['margin'] is None or r['margin']>0)
                np.testing.assert_array_equal(label,r['label'])
                actor.write(streams,r['sides'],f,x,label)
                rows.append(dict(r,sign=sign,mode=mode,n=n))
    with patch.object(baseline,'actor',actor):
        results = [baseline.summary([r for r in rows if r['mode']==mode]) for mode in ('regular','muted')]
    def gain(role):
        return sum(s['project']['target']-s[role]['target'] for s in results)
    diff = sum(np.subtract(s['project']['panels'],s['frozen']['panels']) for s in results)
    retained = all(s['project'][k]>=s['empirical'][k]-2 for s in results for k in ('target','legal'))
    passed = bool(retained and gain('frozen')>=4 and sum(diff>0)>=2)
    return dict(normal=results[0],muted=results[1],passed=passed,improved=passed and gain('empirical')>=4,
        cpu=cpu,branches=sum(r['branches'] for r in rows),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['improved'],r['cpu'],r['branches'])
    for mode in ('normal','muted'):
        for k,v in r[mode].items():
            print(mode,k,*v.values())
