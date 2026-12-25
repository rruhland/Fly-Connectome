"""CL1008. Replay and count all time between decisions, including extra probes."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
from time import process_time
from unittest.mock import patch

import numpy as np

from . import probe_again as run, camera_carry_score as base
from . import return_profile as ramp
from .probe_again import ROOT,play,start
from .camera_carry_score import load,score,sim,prior,replay,paired,SCHEDULE
from .session_play_score import audit,job,trial,check

STEP = start.fit.STEP


def verify(g):
    import cv2
    cv2.setNumThreads(1)
    begin = process_time()
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    slope = json.loads(play.PRIOR.read_text())['slope']
    rows = sim.play.read(ROOT/f'part-{g}.json.gz')
    cold = sim.play.read(base.run.path(g))[0]
    assert all(rows[0][k]==cold[k] for k in
               ('warm','idle','x','estimate','prefix','trace','contacts','detections','lesson'))
    mech = 'alternate' if job.run.alternate(g) else 'original'
    commands,records,last = [],[],None
    u,stops = run.source.calibration()
    with (patch.object(job,'STATE',trial.prior.STATE),patch.object(sim.motor.long_offer,'LAST',59),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          sim.play.engine(run.SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for r,item in zip(rows,base.run.offers(g),strict=True):
            key,level,angle,j = item[0]
            assert all(r[k]==v for k,v in key.items())
            assert (r['role'],r['level'],r['angle'],r['offer'])==('probe',level,angle,j)
            warm = r['warm']
            reset = ramp.commands('ramp',commands[-1]['issued'],[0.]*5) if j else np.empty((0,5))
            np.testing.assert_array_equal([t['issued'] for t in warm],np.vstack([reset,u]))
            np.testing.assert_allclose(r['x']['q'],STEP*np.rint(np.array(
                [warm[len(reset)+i-1]['measured'] for i in stops])/STEP),atol=1e-10)
            assert all(t['issued']==warm[-1]['issued'] for t in r['idle'])
            assert r['estimate']==r['cue']['predictions']['both']
            score.timing.timing(r,cost)
            with run.episode(engine,g,item,last,run.Measure('probe')) as (initial,act,worlds):
                assert all(r[k]==v for k,v in initial.items())
                origin = r['prefix']['origin']
                recovery = replay.prior.check_return(r,dict(trace=r['idle']))
                view = dict(r,trace=[audit.relative(t,origin) for t in r['trace']])
                def tick(header,sample):
                    return audit.relative(act(None,sample),origin)
                audit.audit.verify(view,tick)
                last, = worlds
                assert last.times[-1]==2.
                recovery['blade'] = replay.prior.blade(last)
            commands.extend(warm+r['idle']+r['prefix']['prep'])
            virtual = dict(r,estimate=None,prefix=dict(origin=[0.]*5,prep=[dict(issued=[0.]*5)]))
            label = check.check_lesson(virtual,slope)
            info = dict(seed=r['seed'],estimate=r['estimate'],cue=r['cue'],recovery=recovery,
                        visible=r['x']['wrist'] is not None,feedback=label['adjusted'] is not None,
                        missing=min(map(len,r['x']['views']))<3)
            if level is None:
                m = dict(info,allowed=any(t['started'] or t['obs']['allowed'] for t in view['trace']),
                         wrote=any(any(t['issued']) for t in view['trace']))
                h = None
            else:
                m = score.audit.full.measure(view,info,g)
                m.update(category=prior.category(SCHEDULE[g],j),event=base.event(SCHEDULE[g],j))
                h = score.audit.hold.audit(dict(r,prefix=dict(prep=commands)),actuator)
            records.append((m,h))
            commands.extend(dict(issued=t['issued'],measured=t['measured']) for t in r['trace'])
    assert actuator.returncode==0 and len(records)==11
    return records,process_time()-begin


def budget(groups,traces):
    result = {}
    for k,rows in groups.items():
        counts = []
        for g in range(4):
            q,issued = [],[]
            for m in rows:
                if m['group']!=g:
                    continue
                r = traces[k,m['seed']]
                ticks = r['warm']+r['idle']+r['prefix']['prep']+r['trace']
                assert len(ticks)==115+(110 if not m['offer'] else 140 if k=='probe' else 0)
                q.extend(t['measured'] for t in ticks)
                issued.extend(t['issued'] for t in ticks)
            def path(x):
                return float(np.linalg.norm(np.diff(x,axis=0),axis=1).sum())
            counts.append(dict(seconds=len(q)/30,measured=path(q),issued=path(issued)))
        sec = sum(r['seconds'] for r in counts)
        summary = base.full.summary(rows)
        result[k] = dict(seconds=sec,measured=sum(r['measured'] for r in counts),
                         issued=sum(r['issued'] for r in counts),pairs=summary['pair'],hits=summary['all_active'],
                         pairs_per_min=60*summary['pair']/sec,hits_per_min=60*summary['all_active']/sec)
    return result


def grade(groups,waits,holds,cost):
    result = base.contrast(groups,waits,holds,('probe','nearest','fixed'))
    result.update(budget=cost,events={k:base.by_event(v) for k,v in groups.items()})
    for k in ('nearest','fixed'):
        result['checks'][k]['rate'] = cost['probe']['pairs_per_min']>cost[k]['pairs_per_min']
    return result


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             Path(base.__file__),Path(ramp.__file__),Path(ramp.__file__).with_suffix('.cjs'),
             *[ROOT/f'part-{g}.json.gz' for g in range(4)]}
    old = load(base.ROOT/'results.json',files)
    roles = ('nearest','fixed')
    groups,waits = ({k:old[a][k] for k in roles} for a in ('groups','waits'))
    groups['probe'],waits['probe'] = [],[]
    holds = [h for h in old['holds'] if h['role'] in roles]
    cpu,traces = 0.,{}
    with ProcessPoolExecutor(4) as pool:
        for g,(records,elapsed) in enumerate(pool.map(verify,range(4))):
            cpu += elapsed
            for m,h in records:
                if h is None:
                    waits['probe'].append(m)
                else:
                    groups['probe'].append(m)
                    holds.append(h)
            for p in (base.run.path(g),ROOT/f'part-{g}.json.gz'):
                traces.update({(r['role'],r['seed']):r for r in sim.play.read(p) if r['role'] in groups})
    order = ('probe',*roles)
    base.match(groups,traces,order)
    result = grade(groups,waits,holds,budget(groups,traces))
    base.save(ROOT,files,result,groups,waits,holds,cpu+process_time()-begin)
    print(result['checks'])
    print(result['budget'],result['cpu'])


if __name__=='__main__':
    main()
