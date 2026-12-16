"""CL318. Reconstruct real changes in reference and grade one-step forecasts."""
from pathlib import Path
from copy import deepcopy
from time import process_time,perf_counter_ns
import numpy as np
from . import shared_response as learner, motion_steps as old,unassisted as rally
from . import apex_memory_trials as drop,reach_reserve as revisit
from .unassisted import motor,_read,_write,digest

ROOT = Path('artifacts/cl318_shared_response')
ROLES = ('carry','raw','local','frozen','cold','reset','scramble','velocity','reference','prior203','skip')


def tables(root,files):
    for slot in range(2):
        path = root/f'live-{slot}.json.gz'
        files.add(path)
        for g in _read(path)['games']:
            for p in g['points']:
                yield p['card']['id'],np.array([r[2:] for r in p['obs']]),np.asarray(p['actions'])[:,:5],set()


def wrist(slot,files):
    path = drop.ROOT/f'case-{slot}.json.gz'
    files.add(path)
    row, = [r for r in _read(path)['rows'] if r['role']=='frozen']
    return row['trial']['seed'],np.array([r[1:3] for r in row['history']]),np.asarray(row['trial']['actions'])[:,:5],{s[0] for s in row['feedback']}


def sequence(data,limits):
    key,track,u,peaks = data
    q = learner.encode(track[:,0])
    v = np.diff(q,axis=0,prepend=q[:1])
    ref = track[:,1]
    stride,lo,hi = limits[:,:5]
    wanted = stride*u[:-1]
    reached = np.clip(ref[:-1]+wanted,lo,hi)-ref[:-1]
    np.testing.assert_allclose(reached,np.diff(ref,axis=0),rtol=0,atol=1.e-10)
    active = (np.max(abs(wanted),axis=1)>.002)|(np.max(abs(v[:-1]),axis=1)>.002)
    clip = np.abs(wanted-reached)>1.e-8
    def params(i,step,local=False):
        return learner.features(q[i],v[i],ref[i],reached[i-1] if i else np.zeros(5),step,local)
    samples = [dict(normal=params(i,s),raw=params(i,wanted[i]),local=params(i,s,True),
                    change=q[i+1]-q[i],velocity=v[i],reference=s,peak=i in peaks)
               for i,s in enumerate(reached)]
    return dict(key=key,samples=samples,q=q,ref=ref,active=active,clip=clip)


def features(r,k):
    return r[k] if k in ('raw','local') else r['normal']


def train(games):
    bank = {k:learner.Response(k=='local') for k in ('carry','local','raw','scramble')}
    earlier = old.Motion()
    for g in games:
        samples = g['samples']
        shuffled = np.random.default_rng(318+g['key']).permutation(len(samples))
        for i,r in enumerate(samples):
            for k,m in bank.items():
                x = features(r,k)
                m.predict(x)
                m.observe(x,samples[shuffled[i]]['change'] if k=='scramble' else r['change'])
        earlier.update(g['q'][None],g['ref'][None])
    for k in ('reset','frozen','skip'):
        bank[k] = deepcopy(bank['carry'])
    bank['cold'] = learner.Response()
    return bank,earlier


def evaluate(g,bank,earlier,prior,arm,is_wrist,latency):
    q,ref = g['q'],g['ref']
    initial = np.concatenate((q[:1],q[:-2]))
    before = np.concatenate((ref[:1],ref[:-2]))
    baseline = earlier.step(initial,q[:-1],before,ref[:-1],ref[1:])-q[:-1]
    preds = {k:[] for k in bank}
    for r in g['samples']:
        if r['peak']:
            bank['reset'] = deepcopy(prior)
        for k,m in bank.items():
            x = features(r,k)
            start = perf_counter_ns()
            preds[k].append(m.predict(x))
            if k!='frozen' and not (is_wrist and k=='skip'):
                m.observe(x,r['change'])
            if k=='carry':
                latency.append(perf_counter_ns()-start)
    preds.update(velocity=[r['velocity'] for r in g['samples']],reference=[r['reference'] for r in g['samples']],
                 prior203=baseline)
    pose = arm.pose(q)
    n = pose[:-1,3:]
    errors = []
    for k in ROLES:
        estimate = q[:-1]+np.asarray(preds[k])
        normal = abs(((arm.pose(estimate)[:,:3]-pose[1:,:3])*n).sum(1))*60
        joint = np.abs(estimate-q[1:]).mean(1)*1000.
        errors.append(np.stack((normal,joint),axis=-1))
    mask = g['active']
    return np.stack(errors,axis=1)[mask]


def stats(rows):
    x = np.vstack(rows).mean(0)
    return {k:v.tolist() for k,v in zip(ROLES,x,strict=True)}


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    arm = body.Arm()
    files = {ROOT/'PROTOCOL.md',Path(__file__),body.MODEL,motor.BANK}
    files.update(Path(m.__file__) for m in (learner,old,body,motor))
    limits = motor.Motor(False).limits
    practice = [sequence(d,limits) for d in tables(rally.ROOT,files)]
    back = [sequence(d,limits) for d in tables(revisit.ROOT/'hold',files)]
    assert len(practice)==len(back)==8 and not {g['key'] for g in practice}&{g['key'] for g in back}
    shifts = [sequence(wrist(i,files),limits) for i in range(4)]
    initial,earlier = train(practice)
    latency,first,late,after = [],[],[],[]
    for g in shifts:
        bank = deepcopy(initial)
        result = evaluate(g,bank,earlier,initial['carry'],arm,True,latency)
        first.append(result[:12])
        late.append(result[12:])
        after.append(np.vstack([evaluate(d,bank,earlier,initial['carry'],arm,False,latency) for d in back]))
    groups = {k:stats(v) for k,v in dict(first=first,late=late,revisit=after).items()}
    panels = [{k:stats(v[i::2]) for k,v in dict(first=first,late=late).items()} for i in range(2)]
    p = groups['first']
    early = all(p['carry'][0]<=.9*p[k][0] and all(a['first']['carry'][0]<a['first'][k][0] for a in panels)
                for k in ('cold','velocity','reference'))
    t,s = groups['late'],groups['revisit']
    adaptive = t['carry'][0]<=.9*t['frozen'][0] and s['carry'][0]<=1.05*s['skip'][0]
    counts = {k:dict(ticks=sum(len(g['active']) for g in batch),active=sum(int(sum(g['active'])) for g in batch),
                   clipped=sum(int(g['clip'][g['active']].any(1).sum()) for g in batch))
              for k,batch in [('practice',practice),('drop',shifts),('revisit',back)]}
    return dict(cpu=process_time()-start,early=early,adaptive=adaptive,counts=counts,groups=groups,panels=panels,
                step_p99_us=float(np.percentile(latency,99)/1000),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['early'],r['adaptive'],r['counts'],r['step_p99_us'])
    for k in ROLES:
        print(k,*[np.round(g[k],5) for g in r['groups'].values()])
