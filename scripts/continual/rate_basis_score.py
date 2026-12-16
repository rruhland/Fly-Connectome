"""CL322. Replay the actor, verify controls and group the two aims by launch."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import continual_arrival_score as baseline,reward_coordination_trials as old
from . import rate_basis_trials as job
from .rate_basis_trials import ROOT,actor,motor,digest,_read,_write,base


def results(rows):
    with patch.object(baseline,'actor',actor):
        out = baseline.summary(rows)
    for i,k in enumerate(actor.ROLES):
        for column in ('stable','sides'):
            name = 'legal' if column=='sides' else column
            diff = {}
            for r in rows:
                delta = int(bool(r[column][0]))-int(bool(r[column][i]))
                diff[r['launch']] = diff.get(r['launch'],0)+delta
            assert len(diff)==25
            out[k][name+'_launch_diff'] = [sum(v>0 for v in diff.values()),sum(v<0 for v in diff.values())]
            out[k][name+'_by_group'] = [sum(bool(r[column][i]) for r in rows if r['panel']==p) for p in (1,2)]
    return out


def report():
    from scripts.experimental import tt1065_rotary_transfer as kine
    arm,player = kine.Arm(),motor.Motor(False)
    files = {Path(__file__),Path(job.__file__),Path(baseline.__file__),Path(old.actor.__file__)}
    model,keys,n = job.practice(files)
    inputs = [(p,r,t) for p,s,r,_,t in base.source.inputs(files) if p]
    assert len(inputs)==len({r['launch'] for _,r,_ in inputs}-keys)==25
    rows = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        comparison = old.ROOT/'test'/path.name
        files.update((path,comparison))
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        mode,sign = d['mode'],d['sign']
        assert (mode,sign)==(('regular','muted')[slot//2],(-1,1)[slot%2])
        streams = None
        for r,a,(p,w,t) in zip(d['rows'],_read(comparison)['rows'],inputs,strict=True):
            if streams is None or p!=previous:
                streams = [actor.Stream(k) for k in actor.ROLES]
            previous = p
            assert r['h']==w['h'] and r['launch']==w['launch']==a['launch'] and p==r['panel']
            u,f,x = actor.commands(player,arm,r['h'],streams,sign,model)
            np.testing.assert_array_equal(u,np.asarray(r['u'])[r['index']])
            for k in ('passive','scale','empirical'):
                i,j = actor.ROLES.index(k),old.actor.ROLES.index(k)
                np.testing.assert_array_equal(u[i],a['u'][a['index'][j]])
                assert all(r[l][i]==a[l][j] for l in ('sides','hit','stable'))
            tick,label = motor.cam.measurement(t[mode])
            assert tick==r['tick'] and (r['margin'] is None or r['margin']>0)
            np.testing.assert_array_equal(label,r['label'])
            count = streams[0].memory.n
            actor.write(streams,r['sides'],f,x,label)
            rows.append(dict(r,sign=sign,mode=mode,n=count))
    normal,muted = [results([r for r in rows if r['mode']==m]) for m in ('regular','muted')]
    passed = (all(muted['pan'][k]>=max(muted['constant'][k],muted['shuffle'][k])+3
                  and sum(s['pan'][k]-s['scale'][k] for s in (normal,muted))>=0 for k in ('legal','stable'))
              and all(a>b for a,b in zip(muted['pan']['legal_by_group'],muted['constant']['legal_by_group'],strict=True)))
    return dict(normal=normal,muted=muted,passed=passed,practice_saves=n,model={k:v.tolist() for k,v in model.items()},
        cpu=cpu,branches=sum(r['branches'] for r in rows),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'],r['branches'],r['practice_saves'],r['model'])
    for mode in ('normal','muted'):
        for k,v in r[mode].items():
            print(mode,k,*v.values())
