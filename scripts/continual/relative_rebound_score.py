"""CL1080. Audit the observation prefix used for each cue and reissue every action."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import relative_rebound as run,correlated_writes_score as common,paired_rebound as predict
from .relative_rebound import ROOT,ROLES
from .unbroken_response_score import sim,base,earlier
from .correlated_writes_score import check


def revisions(r,g):
    cond = run.condition(r['role'],g,r['start_response'])
    trace = r['trace']
    z = np.array([t['encoder'] for t in trace])@predict.rate.LEVER*.001
    # Check every event using just the prefix of this causal convolution.
    bend = np.convolve(np.diff(z,prepend=z[0]),cond['kernel'])
    out = []
    origin = None
    for j,t in enumerate(trace):
        e = t['effect']
        if e['label']:
            origin = trace[j-1]['effect']['request']['time']
        b = e['cue']
        if not b or abs(b['at']-j/30)>1.e-9:
            continue
        if r['role']=='prior':
            assert 'adjusted' not in b
            continue
        initial = b.get('adjusted',{}).get('before',b)
        i,k = b['index'],int(np.floor(30*origin+.5))
        assert 0<=k<i<j
        last = e['request']
        dt = last['time']-origin
        v = initial['speed']
        if r['role']!='incoming':
            v += 15*(bend[i+1]-bend[i-1])
        down = -last['incoming'] if r['role']=='speed' else .5*predict.G*dt-(z[i]+bend[i]-z[k])/dt
        up = v+b['ratio']*(v+down)
        arrival = last['time']+2*up/predict.G
        valid = up>.25 and 0<arrival-j/30<14/30
        assert valid==('adjusted' in b)
        if valid:
            center = (np.sqrt(.32*predict.G)-up)/2
            effort = np.clip(center+e['slope']*(-up-center),-.45,.45)
            np.testing.assert_allclose([v,down,up,arrival,effort],
                [b['speed'],b['adjusted']['incoming'],b['rise'],b['time'],b['effort']],atol=1.e-9,rtol=0.)
        out.append(dict(j=j,ordinal=e['n']+2,used=bool(valid),delta_ms=1000*(b['time']-initial['time'])))
    return out


def verify(g):
    start = process_time()
    with patch.multiple(check,run=run,ROLES=ROLES):
        records,updates,_ = check.verify(g)
    rows = sim.play.read(run.path(g))
    setup = earlier.startup(rows)
    reference = [r for r in rows if r['role']=='prior']
    counts = {}
    for k in ROLES:
        history = [r for r in rows if r['role']==k]
        counts[k] = [revisions(r,g) for r in history]
        for a,b in zip(history,reference,strict=True):
            assert all(a[f]==b[f] for f in ('seed','sign','mode','level','angle','warm'))
        for u,v in zip(history[0]['trace'],reference[0]['trace'],strict=True):
            assert u['obs']==v['obs'] and u['encoder']==v['encoder']
            if v['effect']['cue']:
                break
            assert u['issued']==v['issued']
    starts = json.loads((run.prior.ROOT/'results.json').read_text())['starts']
    displaced = starts[(g+2)%4]['response']
    forecasts = [predict.evaluate(r,setup['response'],displaced) for r in reference if r['level']]
    for r in forecasts:
        r['group'] = g
    return records,updates,setup,counts,forecasts,process_time()-start


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             Path(predict.__file__),Path(common.__file__),*[run.path(i) for i in range(4)]}
    for p in (common.ROOT,predict.ROOT):
        files.add(p/'results.json')
        files.update(map(Path,json.loads((p/'results.json').read_text())['pins']))
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    traces,holds,updates,starts,counts,forecasts,cpu = {},[],[],[],[],[],0.
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,initial,revised,estimates,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            starts.append(initial)
            updates.append(writes)
            counts.append(revised)
            forecasts.extend(estimates)
            for k,m,h in records:
                (groups if h is not None else waits)[k].append(m)
                if h is not None:
                    holds.append(h)
            traces.update({(r['role'],r['seed']):r for r in sim.play.read(run.path(g))})
            print('Replayed',g,flush=True)
    assert all(len(groups[k])==32 and len(waits[k])==4 for k in ROLES)
    with patch.object(common,'ALL',ROLES):
        result = common.grade(groups,traces,waits,holds)
    scores = predict.summarize(forecasts)
    result.update(updates=updates,starts=starts,revisions=counts,forecasts=forecasts,fixed=scores)
    base.save(ROOT,files,result,groups,waits,holds,cpu+process_time()-start)
    print(result['checks'],result['cpu'],scores)
    for k,v in result['all'].items():
        print(k,v['pair'],v['triple'],v['all_active'],v['misses'],
              [(r['pair'],r['all_active']) for r in result['cells'][k]])


if __name__=='__main__':
    main()
