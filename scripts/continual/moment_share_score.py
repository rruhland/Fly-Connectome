"""CL1205. Check delivered increments, the motion model and the integrated player."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import first_write_frontier as linear
from . import moment_share as run,frame_play_score as original,paired_turns as paired
from .moment_share import ROOT,ROLES
from .frame_play_score import panel,sim,base,study
from .cross_axis import STEP

BANK = ROOT.parent/'cl758_table_tool/prior.json'
LEVER = np.array([-4.935509953355506,-5.402940663393266,-4.153562072358399])


def moments(w,h):
    mean = np.array(json.loads(BANK.read_text())).mean(axis=0)
    taps = np.diff(np.r_[0,mean,0])
    taps[0] += 1.
    f = np.array([np.convolve(v,taps) for v in w])
    rate = f@np.maximum(0.,1.-abs(np.arange(f.shape[1])+.5-h))
    return np.array([w@np.clip(h-np.arange(8),0.,1.),rate*LEVER*.030])


def cost(w,history,change):
    v = np.array([np.convolve(np.r_[x[::-1],a],y)[7:] for x,a,y in zip(history,change,w)])
    return float(np.sum(np.diff(v,axis=1)**2))


def issued(u,origin,change):
    wanted = u+np.floor(change/STEP+.5)*STEP
    bounded = np.clip(wanted,u-8*STEP,u+8*STEP)
    return np.clip(np.clip(bounded,origin-34*STEP,origin+34*STEP),-34*STEP,34*STEP)


def movements(r):
    origin = np.array(r['prefix']['origin'][1:4])
    last = origin
    history = np.zeros((3,8))
    for t in r['trace']:
        current = np.array(t['issued'][1:4])
        if (note:=t['readout']):
            info = note['balance']
            a,b,w = map(np.array,(info['original'],note['change'],note['weights']))
            m = moments(w,note['h'])
            assert abs(m@(a-b)).max()<1e-9 and abs(a-b).max()<=STEP+1e-12
            n = np.cross(*m)
            if abs(n).max()>=1e-10:
                n /= abs(n).max()
                costs = [cost(w,history,a+j*n) for j in (-1,0,1)]
                d = .5*(costs[0]-costs[2])/(costs[0]+costs[2]-2*costs[1])
                np.testing.assert_allclose(a+n*np.clip(d,-STEP,STEP),b,atol=1e-9,rtol=0.)
            else:
                np.testing.assert_array_equal(a,b)
            before,after = (cost(w,history,x) for x in (a,b))
            if info['cost']:
                assert abs(before-info['cost'])<1e-9 and abs(before-after-info['saved'])<1e-9
            assert after<=before+1e-9
            ref = issued(last,origin,a)
            assert np.array_equal(issued(last,origin,b),current)
            effect = abs(m@(current-ref))
            yield dict(seed=r['seed'],i=t['i'],changed=bool(np.any(ref!=current)),pitch=effect[0],
                       rate=effect[1],raw=before-after,delivered=cost(w,history,ref-last)-cost(w,history,current-last))
        history[:,1:] = history[:,:-1].copy()
        history[:,0] = current-last
        last = current


def verify(g):
    start = process_time()
    reference = linear.verify
    def original_action(note,model):
        reference(dict(note,change=note['balance']['original']),model)
    with patch.multiple(original,run=run,ROLES=ROLES),patch.object(linear,'verify',original_action):
        result = original.verify(g)
    rows = sim.play.read(run.path(g))
    archive = sim.play.read(run.prior.path(g))
    for k,b in zip(ROLES,('guided','startup')):
        ref = [r for r in archive if r['role']==b]
        new = [r for r in rows if r['role']==k]
        for r,s in zip(new,ref,strict=True):
            assert all(r[f]==s[f] for f in ('seed','level','warm','angle','framing','release_z'))
        for x,y in zip(new[0]['trace'],ref[0]['trace'],strict=True):
            assert x['obs']==y['obs'] and x['encoder']==y['encoder']
            if x['issued']!=y['issued']:
                assert x['readout']['balance']['original']==y['readout']['change']
                break
    return (*result[:-1],process_time()-start)


def main():
    start = process_time()
    src = run.prior.ROOT/'results.json'
    archive = json.loads(src.read_text())
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             Path(paired.__file__),ROOT/'PROTOCOL.md',BANK,src,*map(Path,archive['pins']),
             *[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.panel.collect(pool.map(verify,range(4)),ROLES)
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    for k,b in [('guided','guided'),('previous_freeze','startup')]:
        groups[k],waits[k] = archive['groups'][b],archive['waits'][b]
        holds.extend(dict(r,role=k) for r in archive['holds'] if r['role']==b)
        traces.update({(k,r['seed']):dict(r,role=k) for g in range(4)
                       for r in sim.play.read(run.prior.path(g)) if r['role']==b})
    scores = study.summarize(groups,waits,traces)
    for k in ROLES:
        moves = [m for (role,_),r in traces.items() if role==k for m in movements(r)]
        scores[k]['balance'] = dict(n=len(moves),changed=sum(t['changed'] for t in moves),
                    worse=sum(t['delivered']<0 for t in moves),
                    total={j:sum(t[j] for t in moves) for j in ('raw','delivered')},
                    max={j:max(t[j] for t in moves) for j in ('pitch','rate')})
    contrasts = study.compare('balance',groups,waits,traces,scores)
    for k,c in contrasts.items():
        def rows(role):
            return {seed:dict(r,g=r['offer']) for (j,seed),r in traces.items() if j==role and r['level'] is not None}
        data = paired.panel(rows('balance'),rows(k))
        c['individual'] = data
        c['complete'] = {side:paired.totals([r['complete'][side]['measured'] for r in data['data']])
                         for side in ('learner','reset')}
    contrast = contrasts['guided']
    a,b = [contrast['motion'][k] for k in ('balance','guided')]
    ratios = [a[k]/b[k] for k in ('fast','jerk')]
    contrast['checks'].update(hits=scores['balance']['all']['all_active']>=scores['guided']['all']['all_active'],
              motion=min(ratios)<=.9 and max(ratios)<=1.05 and .9<=a['speed']/b['speed']<=1.1,
              preparation=not contrast['new_sustained'])
    d.update(statistics=scores,contrasts=contrasts,passed={k:all(c['checks'].values()) for k,c in contrasts.items()})
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'],s.get('balance'))
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
