"""Grade both requested landing halves for every shared contact setup."""
from pathlib import Path
import numpy as np
from . import moving_contact as run
from .moving_contact import ROOT,ROLES,OPTIONS,base,drop,skill,digest,_read,_write


def summary(rows):
    labels = np.array([[t['side'] for t in r['trials']] for r in rows]).reshape(len(rows),len(ROLES),2)
    target = labels==[-1,1]
    legal = labels!=0
    out = {}
    for i,k in enumerate(ROLES):
        trials = [(r['start'],t) for r in rows for t in r['trials'] if t['key']==k]
        out[k] = dict(contact=sum(t['hit'] for _,t in trials),
            early=sum(t['hit'] and t['tick']<=s for s,t in trials),
            paired=int(target[:,i].all(1).sum()),legal=int(legal[:,i].sum()),target=int(target[:,i].sum()),
            gain=int((target[:,0]&~target[:,i]).sum()),loss=int((~target[:,0]&target[:,i]).sum()),
            rescued=int((legal[:,0]&~legal[:,i]).sum()),displaced=int((~legal[:,0]&legal[:,i]).sum()))
    return out


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__)}
    rows = []
    cpu = 0.
    player = base.motor.Motor(False)
    arm = body.Arm()
    stride,lo,hi = player.limits[:,:5]
    for slot in range(4):
        angles,_ = drop.learn(arm,slot)
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(p)==v for p,v in d['pins'].items())
        cpu += d['cpu']
        assert len({r['launch'] for r in d['rows']})==len(d['rows'])==12
        for r in d['rows']:
            orig,start,v = run.setup(player,r['h'])
            np.testing.assert_array_equal(v,r['incoming'])
            assert start==r['start']
            for (k,s),t in zip(OPTIONS,r['trials'],strict=True):
                assert (k,s)==(t['key'],t['sign'])
                u = orig.copy()
                if k!='original':
                    u[start:] = 0
                ref = np.asarray(r['h']['ref'][:5])
                seen = {tick:(np.array(q),x) for tick,q,x in t['readings']}
                for j in range(len(u)):
                    if j in seen:
                        assert start<=j<start+10 and k!='original'
                        q,x = seen[j]
                        np.testing.assert_allclose(ref,x,rtol=0,atol=1e-10)
                        u[j] = skill.command(arm,q,np.asarray(x),stride,run.request(s,v),angles[k])
                    ref = np.clip(ref+stride*u[j],lo,hi)
                np.testing.assert_array_equal(u,t['u'])
                assert abs(u).max()<=.800000001
            rows.append(r)
    panels = [summary([r for r in rows if r['panel']==i]) for i in range(3)]
    all_rows = summary(rows)
    a,b = all_rows['all'],all_rows['original']
    passes = all(g['all']['target']>max(g[k]['target'] for k in ('none','hold')) for g in panels)
    keep = a['legal']>=.9*b['legal']
    return dict(stats=all_rows,panels=panels,passed=passes and keep and a['target']>b['target'] and
                a['paired']>=24,retained=keep,cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    result = report()
    _write(ROOT/'results.json',result)
    for k,g in result['stats'].items():
        print(k,g,[p[k]['target'] for p in result['panels']])
    print(result['cpu'],result['passed'])
