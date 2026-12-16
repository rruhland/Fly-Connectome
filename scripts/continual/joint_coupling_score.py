"""Reconstruct each CL324 decision from its own prior encoder observations."""
from pathlib import Path
import numpy as np
from . import joint_coupling_trials as job,continual_arrival_trials as control
from .joint_coupling_trials import ROOT,learner,motor,digest,_read,_write


def summary(data):
    r = data['rows']
    m = np.array([x['maps'] for x in r])
    err = np.linalg.norm(m-job.interface(data['sign']),axis=(2,3))
    y = np.array([x['award'] for x in r],bool)
    legal,stable = y[:,:,0],y.all(2)
    panel = np.array([x['panel'] for x in r])
    n = np.array([x['n'] for x in r])
    hits = np.sum([x['hit'] for x in r],0)
    early = [n==0,n==1,(n>1)&(n<=4),n>=5]
    f = learner.ROLES.index('frozen')
    return {k:dict(legal=int(legal[:,i].sum()),stable=int(stable[:,i].sum()),contacts=int(hits[i]),
           saved=int((legal[:,i]&~legal[:,f]).sum()),lost=int((~legal[:,i]&legal[:,f]).sum()),
           groups=[int(legal[panel==p,i].sum()) for p in range(3)],
           curve=[int(legal[b,i].sum()) for b in early],
           error=[float(err[b,i].mean()) for b in early]) for i,k in enumerate(learner.ROLES)}


def criterion(groups,k):
    if groups[0][k]['lost']>2:
        return False
    for g in groups[1:]:
        v,f = g[k],g['frozen']
        if v['legal']<max(f['legal']+5,g['first']['legal']+2) or v['stable']<=f['stable']:
            return False
        if sum(a>b for a,b in zip(v['groups'],f['groups'],strict=True))<2:
            return False
    return True


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(job.__file__),Path(control.__file__)}
    player,arm = motor.Motor(False),body.Arm()
    lag,seen = job.training(files)
    previous = []
    for i in range(2):
        path = control.ROOT/f'case-{i}.json.gz'
        files.add(path)
        previous.append(_read(path)['rows'])
    cpu = branches = 0
    groups,times = [],[]
    for slot in range(3):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        cpu += d['cpu']
        assert all(digest(k)==v for k,v in d['pins'].items())
        assert len(d['rows'])==len({r['launch'] for r in d['rows']}-seen)==40
        assert d['sign']==(0,1,-1)[slot]
        true = job.interface(d['sign'])
        for j,r in enumerate(d['rows']):
            n = r['n']
            if n==0:
                banks = {k:learner.Map(k,lag) for k in learner.ROLES}
            assert banks['carry'].n==n
            h = r['h']
            old = previous[n%2][j]
            assert old['h']==h and old['launch']==r['launch'] and old['panel']==r['panel']
            goal = learner.target(player,arm,h,(-1,1)[n%2])
            ref = np.asarray(h['ref'][:5])
            u,m = job.role_commands(banks,player.limits,ref,goal,true)
            np.testing.assert_array_equal(u,r['issued'])
            np.testing.assert_array_equal(m,r['maps'])
            frozen = learner.ROLES.index('frozen')
            reset = learner.prior.ROLES.index('reset')
            np.testing.assert_array_equal(u[frozen],old['u'][old['index'][reset]])
            if slot==0:
                assert bool(old['sides'][reset])==r['award'][frozen][0]
                assert old['stable'][reset]==all(r['award'][frozen])
                assert old['hit'][reset]==r['hit'][frozen]
            for i,b in enumerate(banks.values()):
                enc = np.asarray(r['enc'][i])
                np.testing.assert_array_equal(enc[0],learner.sensor.encoder(np.asarray(h['q'][:5])))
                b.update(enc,ref,u[i],player.limits)
            branches += r['branches']
            times.append(r['ns'][0])
        groups.append(summary(d))
    return dict(cpu=cpu,branches=branches,groups=groups,update_p99_ms=float(np.percentile(times,99)*1e-6),
        gates={k:criterion(groups,k) for k in ('carry','raw','simple','diagonal','last')},
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['gates'],r['cpu'],r['branches'],r['update_p99_ms'])
    for k in learner.ROLES:
        print(k,*[(v['legal'],v['stable'],v['saved'],v['lost'],v['groups']) for g in r['groups'] for v in [g[k]]])
