"""CL1154. Verify the pose and lift parts against separately reconstructed normal equations."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import span_play as run,level_transfer as control,roll_grip_score as grip
from . import response_span as span,clear_desk_score as prior,first_write_frontier as linear
from .span_play import ROOT,ROLES
from .clear_desk_score import sim,matched,base,stats,pilot


def check_span(history,mode):
    initial = json.loads(span.prior.corrected.STATE.read_text())['broad']
    precision = np.linalg.inv(initial['P'])
    rhs = precision@initial['mean']
    q,u,_,_,_,_ = span.data(history)
    x = span.design(u)
    i,count = 0,0
    for r in history:
        for t in r['warm']+r['idle']+r['prefix']['prep']+r['trace']:
            if i>=3:
                a = (np.eye(3)[:,:,None]*x[i-2:i+1].sum(axis=0)[:,None,:]).reshape(3,24)
                precision += a.T@a/3
                rhs += a.T@(q[i]-q[i-3])/3
            if t.get('readout'):
                v = t['readout']
                assert v['mode']==mode
                np.testing.assert_allclose(v['pose'],np.linalg.solve(precision,rhs).reshape(3,8),atol=1e-9,rtol=0)
                count += 1
            i += 1
    assert i==len(q)
    return count


def separate(linearize):
    def model(prefix,origin,taps,h):
        last = prefix[-1]
        v = last['readout']
        other = prefix[:-1]+[dict(last,readout=dict(v,weights=v['pose']))]
        p,a = linearize(other,origin,taps,h)
        if v['mode']=='split':
            pf,af = linearize(prefix,origin,taps,h)
            p[1:],a[1:] = pf[1:],af[1:]
        return p,a
    return model


def verify(g):
    start = process_time()
    with patch.multiple(prior,run=run,ROLES=ROLES),patch.object(linear,'linearize',separate(linear.linearize)):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(run.prior.path(g)) if r['role']=='blade']
    counts = {}
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        counts[k] = check_span(history,k)
        assert history[0]['prefix']==ref[0]['prefix']
        assert history[0]['leveling']==ref[0]['leveling']
        for r,t in zip(history,ref,strict=True):
            assert all(r[x]==t[x] for x in ('seed','offer','level','angle','mode','sign'))
            grip.reference.check_view(r,'blade',[])
    return records,writes,signals,counts,process_time()-start


def compare(k,b,groups,traces,waits,scores):
    c = matched.contrast(k,b,groups,traces,waits)
    m = c['motion']
    change = c['changes']
    lost = [r['seed'] for r,s in zip(groups[k],groups[b],strict=True) if s['triple'] and not r['triple']]
    c['lost_triples'] = lost
    c['checks'] = dict(hits=change['active']['drop_best_group']>0,
                       retained=not (change['second']['losses'] or change['pair']['losses'] or lost),
                       starts=not c['new_misses'],quiet=set(scores[k]['sustained'])<=set(scores[b]['sustained']),
                       smooth=all(m[k][f]<=1.1*m[b][f] for f in ('jerk','fast')))
    return c


def main():
    start = process_time()
    source = control.ROOT/'results.json'
    reference = json.loads(source.read_text())
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,*map(Path,reference['pins']),
             Path(run.__file__).with_suffix('.cjs'),Path(run.__file__).with_name('span_fit.cjs'),
             Path(span.__file__),span.ROOT/'results.json',*[run.path(g) for g in range(4)]}
    refs = ('blade','startup','generic')
    groups,waits,signals = [dict({k:[] for k in ROLES},**{k:reference[t][k] for k in refs})
                            for t in ('groups','waits','signals')]
    holds = reference['holds'][:]
    traces,updates,counts,cpu = {},[],[],0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,visual,audit,elapsed) in enumerate(pool.map(verify,range(4))):
            for k,r,h in records:
                if h is None:
                    waits[k].append(r)
                else:
                    groups[k].append(r)
                    holds.append(dict(h,role=k))
            for k in ROLES:
                signals[k].extend(visual[k])
            for data in (run,run.prior,control):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(data.path(g)) if r['role'] in groups})
            updates.append(writes)
            counts.append(audit)
            cpu += elapsed
            print('Verified',g,flush=True)
    scores = {k:stats(v,waits[k]) for k,v in groups.items()}
    visibility = {k:pilot.summarize(v) for k,v in signals.items()}
    contrasts = {k:{b:compare(k,b,groups,traces,waits,scores) for b in groups if k!=b} for k in ROLES}
    d = dict(statistics=scores,updates=updates,signals=signals,visibility=visibility,
             contrasts=contrasts,counts=counts,
             passed={k:all(all(contrasts[k][b]['checks'].values()) for b in refs) for k in ROLES})
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
