"""Reissue all training contrasts and verify the opposite-target test."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import continual_arrival_score as baseline, reward_coordination_trials as job
from .reward_coordination_trials import ROOT,runner,actor,motor,digest,_read,_write,base,prepare


def check(path,files):
    files.add(path)
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    return d


def report():
    from scripts.experimental import tt1065_rotary_transfer as kine
    arm,player = kine.Arm(),motor.Motor(False)
    files = {Path(__file__),Path(job.__file__),Path(baseline.__file__)}
    inputs = [(p,r,t) for p,s,r,_,t in base.source.inputs(files)]
    assert len(inputs)==len({r['launch'] for _,r,_ in inputs})==40
    rows,practice_rows,bank = [],[],{}
    cpu = 0.
    for practice,slot in [(True,2),(True,3)]+[(False,i) for i in range(4)]:
        dest = ROOT/('practice' if practice else 'test')
        path = dest/f'case-{slot}.json.gz'
        d = check(path,files)
        cpu += d['cpu']
        mode,sign = d['mode'],d['sign']
        assert (mode,sign)==(('regular','muted')[slot//2],(-1,1)[slot%2])
        model = prepare(practice,slot,files)
        if not practice:
            bank[str(-sign)] = {k:v.tolist() for k,v in model.items()}
            old = check(runner.ROOT/path.name,files)
        assert len(d['rows'])==(15 if practice else 25)
        for p in ([0] if practice else [1,2]):
            streams = [actor.Stream('passive' if practice else k) for k in actor.ROLES]
            archive = [(r,t) for panel,r,t in inputs if panel==p]
            group = [r for r in d['rows'] if r['panel']==p]
            assert len(group)==(15,13,12)[p]
            for n,(r,(w,t)) in enumerate(zip(group,archive,strict=True)):
                assert r['h']==w['h'] and r['launch']==w['launch']
                u,f,x = actor.commands(player,arm,r['h'],streams,sign,model)
                np.testing.assert_array_equal(u,np.asarray(r['u'])[r['index']])
                if not practice:
                    a, = [a for a in old['rows'] if a['launch']==r['launch']]
                    for k in ('passive','reset','empirical'):
                        i,j = actor.ROLES.index(k),actor.prior.ROLES.index(k)
                        np.testing.assert_array_equal(u[i],a['u'][a['index'][j]])
                        assert all(r[l][i]==a[l][j] for l in ('sides','hit','stable'))
                tick,label = motor.cam.measurement(t[mode])
                assert tick==r['tick'] and (r['margin'] is None or r['margin']>0)
                np.testing.assert_array_equal(label,r['label'])
                actor.write(streams,r['sides'],f,x,label)
                dst = practice_rows if practice else rows
                dst.append(dict(r,sign=sign,mode=mode,n=n))
    assert not {r['launch'] for r in rows}&{r['launch'] for r in practice_rows}
    train = np.array([r['sides'] for r in practice_rows])!=0
    evidence = (train[:,:5]!=train[:,5:]).sum(1)
    with patch.object(baseline,'actor',actor):
        normal,muted = [baseline.summary([r for r in rows if r['mode']==m]) for m in ('regular','muted')]
    for result,m in ((normal,'regular'),(muted,'muted')):
        for i,k in enumerate(actor.ROLES):
            def count(fn):
                return sum(int(r['sides'][i]!=0) for r in rows if r['mode']==m and fn(r))
            result[k]['by_panel'] = [count(lambda r:r['panel']==p) for p in (1,2)]
            result[k]['legal_curve'] = [count(lambda r:a<=r['n']<b) for a,b in ((0,1),(1,2),(2,5),(5,13))]
    def diff(result,k):
        return result['earned']['legal']-result[k]['legal']
    def gain(k):
        return diff(normal,k)+diff(muted,k)
    passed = (diff(muted,'passive')>=4 and diff(normal,'passive')>=-2
              and all(a>b for a,b in zip(muted['earned']['by_panel'],muted['passive']['by_panel'],strict=True))
              and min(gain('reverse'),gain('shuffle'))>0 and gain('scale')>=0)
    return dict(normal=normal,muted=muted,passed=passed,bank=bank,cpu=cpu,
        pairs_informative=evidence.reshape(2,15).tolist(),practice_legal=int(train.sum()),
        branches=sum(r['branches'] for r in rows+practice_rows),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'],r['branches'],r['pairs_informative'])
    for mode in ('normal','muted'):
        for k,v in r[mode].items():
            print(mode,k,*v.values())
