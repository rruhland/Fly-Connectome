"""CL1121. Reconstruct both velocity conditions and check paired arm movements."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from time import process_time
from unittest.mock import patch

import numpy as np

from . import follow_lift as run, first_write_frontier as lin, one_setup_score as prior
from .follow_lift import ROLES, ROOT, desk
from .one_setup_score import check,sim,base,flight,parent,full


def audit(prefix,origin,taps,extra):
    """Build the design in tick order from measured motion and past receipts."""
    v = prefix[-1]['readout']
    h = v['h']
    np.testing.assert_allclose(v['period'],60*np.sqrt(.09/parent.physical.G),rtol=0,atol=1.e-10)
    later = h+v['period']
    weights = np.array(v['weights'])
    q = np.array([t['encoder'] for t in prefix])
    du = np.diff([t['issued'][1:4] for t in prefix[:-1]],axis=0)[-8:][::-1]
    future = np.array([(du[:7-i].T*weights[:,i+1:]).sum(axis=1) for i in range(8)])
    pitch = (q[-1]-origin).sum()+np.clip(h-np.arange(8),0,1)@future.sum(axis=1)
    dz = np.r_[np.diff(q@lin.LEVER),future@lin.LEVER]*.030
    times = np.arange(1-len(q),8)
    n = int(np.ceil(later))
    lag = np.arange(n)
    rows = [(np.clip(h-lag[:,None]-np.arange(8),0,1)@weights.T).ravel()]
    obs = [pitch]
    for t,k in [(h,a) for a in taps]+[(later,extra)]:
        curve = np.interp(t-.5-np.arange(len(k)),times,dz,left=0,right=0)
        obs.append(k@curve)
        columns = []
        for w,lever in zip(weights,lin.LEVER):
            impulse = np.convolve(w,k)
            speed = np.interp(t-lag-.5,np.arange(-1,len(impulse)+1),np.r_[0,impulse,0])
            columns.append(.030*lever*np.where(t>lag,speed,0))
        rows.append(np.stack(columns,axis=1).ravel())
    x = np.stack(rows)
    ridge = np.diag([.35]+[2*.016]*4+[.016])
    target = np.r_[v['aim'],np.repeat(v['demand'],5)]
    delta = np.linalg.lstsq(np.vstack([np.linalg.solve(ridge,x),np.eye(x.shape[1])]),
                           np.r_[np.linalg.solve(ridge,target-obs),np.zeros(x.shape[1])],rcond=None)[0]
    np.testing.assert_allclose(obs,v['pending'],atol=1.e-8,rtol=0)
    np.testing.assert_allclose(delta[:3],v['change'],atol=1.e-8,rtol=0)


def verify(g):
    start = process_time()
    with patch.multiple(check,run=run,ROLES=ROLES),patch.object(flight,'inputs',parent.inputs):
        records,updates,_ = check.verify(g)
    rows = sim.play.read(run.path(g))
    startup = parent.earlier.startup(rows)
    taps = lin.kernels(json.loads(lin.FILTERS.read_text()))
    count = 0
    for k in ROLES:
        response = run.mode_play.kernel(startup['response']) if k=='measured' else [0.]*30
        extra = lin.kernels([response])[0]
        lessons = []
        for r in (r for r in rows if r['role']==k):
            opening = next((t['opening'] for t in r['trace'] if t['opening']),None)
            if opening:
                assert abs(opening['ratio']-prior.law('carry',lessons))<1.e-12
            ratio = next((t['effect']['ratio'] for t in r['trace'] if t['effect']['ratio'] is not None),None)
            if ratio is not None:
                lessons.append(ratio)
            for i,t in enumerate(r['trace']):
                if t['readout']:
                    audit(r['trace'][:i+1],np.array(r['prefix']['origin'][1:4]),taps,extra)
                    count += 1
    return records,updates,startup,count,process_time()-start


def contrast(a,b,groups,traces,waits):
    pair = {k:[dict(r) for r in groups[k]] for k in (a,b)}
    for r,s in zip(pair[a],pair[b],strict=True):
        assert r['seed']==s['seed']
        blocks = [base.paired.extract(traces[m['role'],m['seed']]) for m in (r,s)]
        n = min(map(len,blocks))
        for m,block in zip((r,s),blocks):
            m['windows'] = {b:{'measured':base.paired.measure(block[:n],'measured')}} if n else {}
    changes = full.compare(*pair.values(),full.strongest(pair[a]+pair[b]))
    motion = {k:base.paired.totals([r['windows'][b]['measured'] for r in v if b in r['windows']])
              for k,v in pair.items()}
    assert motion[a]['seconds']==motion[b]['seconds']
    def flags(k):
        return {r['seed'] for r in pair[k]+waits[k] if r['recovery']['blade']['flag']}
    new_misses = [r['seed'] for r,s in zip(pair[a],pair[b],strict=True)
                  if r['gate'] is None and s['gate'] is not None]
    return dict(changes=changes,motion=motion,new_misses=new_misses,flags=sorted(flags(a)-flags(b)))


def main():
    start = process_time()
    old = desk.ROOT/'results.json'
    data = json.loads(old.read_text())
    files = {Path(__file__),ROOT/'PROTOCOL.md',old,Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             Path(lin.__file__),Path(run.mode_play.__file__),Path(run.mode_play.fit.__file__),
             *[run.path(i) for i in range(4)],*map(Path,data['pins'])}
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    groups['carry'],waits['carry'] = data['groups']['carry'],data['waits']['carry']
    holds = [r for r in data['holds'] if r['role']=='carry']
    starts,updates,traces,cpu,count = [],[],{},0.,0
    with ProcessPoolExecutor(4) as pool:
        for g,(records,writes,calibration,n,elapsed) in enumerate(pool.map(verify,range(4))):
            starts.append(calibration)
            updates.append(writes)
            cpu += elapsed
            count += n
            for k,r,h in records:
                if h is None:
                    assert not r['allowed'] and not r['wrote']
                    waits[k].append(r)
                else:
                    assert r['write'] is None or r['write']>=0
                    r['event'] = r['category'] = 'repeat' if r['offer'] else 'cold'
                    groups[k].append(r)
                    holds.append(h)
            for p in (run.path(g),desk.path(g)):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(p) if r['role'] in groups})
    stats = {k:dict(all=full.summary(v),first=full.summary([r for r in v if not r['offer']]),
                    later=full.summary([r for r in v if r['offer']]),
                    cells=[full.summary([r for r in v if r['group']==g]) for g in range(4)],
                    flags=[r['seed'] for r in v+waits[k] if r['recovery']['blade']['flag']])
             for k,v in groups.items()}
    contrasts = {k:contrast('measured',k,groups,traces,waits) for k in ('rigid','carry')}
    a = contrasts['carry']
    pair = a['changes']['pair']
    tests = dict(play=pair['net']>=2 and pair['drop_best_group']>0 and pair['flex']>0,
                 retained=not pair['losses'] and not a['changes']['second']['losses'],
                 motion=all(a['motion']['measured'][f]<=1.1*a['motion']['carry'][f] for f in ('fast','jerk')),
                 starts=not a['new_misses'] and not a['flags'],
                 specific=all(contrasts['rigid']['changes'][f]['net']>0 for f in ('active','pair')))
    d = dict(starts=starts,updates=updates,statistics=stats,contrasts=contrasts,
             checks=tests,readouts=count,passed=all(tests.values()))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    print(d['cpu'],count,tests)
    for k,v in stats.items():
        print(k,v['all'])


if __name__=='__main__':
    main()
