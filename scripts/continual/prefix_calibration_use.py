"""CL1757. Audit the optical lessons and their direct effect at a fixed movement prefix."""
from copy import deepcopy
from collections import Counter

import numpy as np

from . import prefix_calibration as policy, track_age as age, intercept_memory as direct
from .prefix_calibration import optical

PROBES = ('full','reset','held','zero','unit')
COUNT = 2*np.pi/4096


def movement(r, camera, judge, gain, f, bank, ref, limits, opening):
    """Change just this gain readout while keeping all judge coefficients fixed."""
    v = r['revision']
    initial = direct.read(bank,f,ref,limits)
    correction = gain*(v['weight']*np.asarray(v['delta']))
    revision = f+correction if f[2]+correction[2]>0 else f
    if np.array_equal(revision,f):
        tape = initial
    else:
        tape = age.cal.reconcile(initial,direct.read(bank,revision,ref,limits))
    raw = False
    if not opening:
        pair,shift = age.window(camera,v['length'],f,gain)
        assert shift==0
        if pair is not None and judge.predict(pair)['use']:
            tape = age.cal.reconcile(initial,direct.read(bank,pair[1],ref,limits))
            raw = True
    return tape,raw


def effect(r,camera,observations,actions,offset,judge,bank,limits,opening,candidates):
    """Bound all comparisons to a shared observed prefix of at most eight changed writes."""
    k = r['tick']-offset
    f = np.asarray(r['choice']['f'])
    ref = np.asarray(observations[k][3])
    stride,lo,hi = limits[:,:5]
    stop = min(k+12,len(actions),r.get('recovery',offset+len(actions))-offset)
    assert stop>k+4

    def trial(value):
        u,used = movement(r,camera,judge,value,f,bank,ref,limits,opening)
        track = []
        q = ref
        for a in u[:stop-k]:
            q = np.clip(q+stride*a,lo,hi)
            track.append(q)
        return u[4:stop-k],used,np.array(track)

    current,raw,path = trial(r['revision']['gain'])
    assert np.array_equal(current, np.asarray(actions[k+4:stop])[:,:5])
    assert raw==r['revision'].get('decision',{}).get('use',False)
    probes = {}
    for name,value in candidates.items():
        u,alt,p = trial(value)
        probes[name] = dict(gain=value,changed=not np.array_equal(current,u),switch=raw!=alt,
                            peak_command=float(abs(current-u).max()),peak_counts=float(abs(path-p).max()/COUNT))
    return dict(tick=k+4+offset,raw=raw,n=len(current),probes=probes)


def analyze(games,role,bank,limits):
    """Rebuild every update from previously visible camera samples and the public label."""
    judge = age.Competition()
    protected = optical.Gain()
    uncut = optical.Gain()
    kept = 0
    decisions = []
    retained = []
    evidence = {name:Counter() for name in ('durable','temporary')}
    for i,g in enumerate(games):
        cursor = 0
        live = deepcopy(protected)
        reset = optical.Gain()
        allowed = True
        count = kept
        requests = iter(g['requests'])
        leg = 0
        for point in g['points']:
            obs = point['obs']
            camera = [o[1] for o in obs]
            for j in range(point['offers']):
                leg += 1
                r = next(requests)
                v = r['revision']
                assert count==r['history'] and live.read()==v['gain']
                f = np.array(r['choice']['f'])
                t = r['tick']-cursor
                seen = camera[:t+5]
                assert len(seen)==t+5
                short = v['length']<=4
                if short:
                    candidates = dict(full=uncut.read(),reset=reset.read(),held=protected.read(),
                                      zero=0.,unit=1.)
                    control = effect(r,seen,obs,point['actions'],cursor,judge,bank,limits,j==0,candidates)
                    decisions.append(dict(i=i,leg=leg,age=v['length'],before=count,gain=live.read(),
                                          won=leg<=g['returns'],first=allowed,**control))
                if j:
                    pair,shift = age.window(seen,v['length'],f,live.read())
                    if pair is not None and not shift:
                        assert judge.predict(pair)==v['decision']
                    if pair is not None and 'later' in v and (role=='early' or not shift):
                        label = age.shifted(v['later'],shift)
                        assert v['learned_at']>4
                        assert v['teaching']==dict(credit=age.credit(pair,label),earlier=shift)
                        judge.add(pair,label)
                    else:
                        assert 'teaching' not in v
                if 'later' in v:
                    q = v['learned_at']
                    at,target = optical.cam.measurement(camera[t:t+q+1])
                    assert at==q and at>4 and np.array_equal(target,v['later'])
                    d,w = optical.change(seen[t],seen[-1])
                    assert np.array_equal(d,v['delta']) and w==v['weight']
                    before = live.read()
                    z = (w*d)[:3]/optical.SCALE
                    y = (target-f)[:3]/optical.SCALE
                    count += policy.learn(live,r)
                    policy.learn(reset,r)
                    policy.learn(uncut,r)
                    evidence['durable' if allowed else 'temporary'].update(
                        labels=1,faults=int(leg>g['returns']),short=int(short),weight=float(z@z),
                        numerator=float(z@y),moving=int(before!=live.read()))
                if short:
                    allowed = False
            cursor += len(obs)
        assert next(requests,None) is None
        prior = policy.describe(protected,kept)
        protected,kept = policy.commit(protected,kept,g['requests'])
        retained.append(dict(i=i,opening=prior,kept=policy.describe(protected,kept),
                             end=policy.describe(live,count),all_seen=uncut.read(),judge_n=len(judge.samples)))
    durable = evidence['durable']
    assert kept==durable['labels'] and abs(durable['weight']+1-protected.norm)<1.e-10
    assert abs(durable['numerator']-protected.cross)<1.e-10
    stats = {}
    for name in PROBES:
        rows = [d['probes'][name] for d in decisions]
        stats[name] = dict(changed=sum(a['changed'] for a in rows),switch=sum(a['switch'] for a in rows),
                           one_count=sum(a['peak_counts']>=1 for a in rows),
                           max_counts=max(a['peak_counts'] for a in rows),
                           median_counts=float(np.median([a['peak_counts'] for a in rows])))
    return dict(decisions=decisions,evidence=evidence,history=retained,stats=stats,
                weight=durable['weight']/(uncut.norm-1),raw=sum(r['raw'] for r in decisions))
