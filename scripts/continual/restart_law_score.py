"""CL1126. Check one scalar restored per restart and replay all decisions."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch
import numpy as np

from . import restart_law as run, unbroken_response_score as continuous, settle_prediction as quiet
from .restart_law import ROOT,ROLES,play
from .setup_transfer_score import matched,base,full,stats
from .one_setup_score import parent,flight,sim


def verify(i):
    start = process_time()
    raw = sim.play.read
    rows = raw(run.path(i))
    assert len(rows)==3*len(ROLES)
    blade = quiet.audit.blade
    def capture(world):
        return dict(blade(world),windows=quiet.windows(world))
    arms = json.loads(continuous.study.corrected.STATE.read_text())
    records,writes = [],{}
    with (run.setup(i),patch.object(flight,'inputs',parent.inputs),patch.object(quiet.audit,'blade',capture)):
        for role in ROLES:
            history = [r for r in rows if r['role']==role]
            assert [r['offer'] for r in history]==[0,1,2]
            assert all(history[0][k]==rows[0][k] for k in ('warm','idle','prefix','wrist_ms','delay_ms'))
            writes[role] = continuous.dense(history,arms)
            def select(path):
                return history if path==run.path(i) else raw(path)
            with patch.object(sim.play,'read',select):
                group,_ = continuous.replay.verify(i%4,(role,),continuous.forecast)
            prior = run.restore(i,role)
            lessons = [] if prior is None else [prior]
            for (k,r,h),sample in zip(group,history,strict=True):
                assert k==role and r['seed']==sample['seed']
                law = mean(lessons) if lessons else .8
                t = next((t for t in sample['trace'] if t['opening']),None)
                if t:
                    request = t['effect']['request']
                    rise = -law*request['incoming']
                    np.testing.assert_allclose([t['opening'][a] for a in ('ratio','rise','time')],
                        [law,rise,request['time']+2*rise/parent.physical.G],atol=1e-10,rtol=0)
                else:
                    assert all(v['issued']==sample['prefix']['origin'] for v in sample['trace'])
                lesson = run.lesson(sample['trace'])
                receipt = dict(parent.timing(sample),ratio=law,lesson=lesson)
                if h is None:
                    assert not (r['allowed'] or r['wrote'] or t) and lesson is None
                if lesson is not None:
                    lessons.append(lesson)
                records.append((k,dict(r,group=i,receipt=receipt,role=role),h))
    return records,writes,process_time()-start


def summary(rows):
    ms = [abs(r['receipt']['error_ms']) for r in rows if 'error_ms' in r['receipt']]
    return dict(full.summary(rows),timed=len(ms),mae_ms=mean(ms) if ms else None,
                prior_mae=mean(abs(r['receipt']['ratio']-r['level']) for r in rows))


def compare(groups,waits,traces,scores):
    # The historical comparator indexes six groups. Recompute by installation over all eight.
    contrast = matched.contrast('local','cold',groups,traces,waits)
    change = contrast['changes']
    for field in full.FIELDS:
        values = [sum(r[field] for r in change['records'] if r['group']==i) for i in range(8)]
        assert sum(values)==change[field]['net']
        change[field].update(by_group=values,drop_best_group=sum(values)-max(values))
    first = {k:s['first']['second'] for k,s in scores.items()}
    a,b = ([r for r in groups[k] if not r['offer']] for k in ('local','cold'))
    delta = [full.counts(x)['second']-full.counts(y)['second'] for x,y in zip(a,b,strict=True)]
    motion = contrast['motion']
    tests = dict(first=all(first['local']>first[k] for k in ROLES[1:]),
                 multiple=sum(delta)>max(delta),pairs=not change['pair']['losses'],
                 retained=all(change[k]['net']>=0 for k in ('second','pair')),
                 starts=not contrast['new_misses'],
                 settled=set(scores['local']['sustained'])<=set(scores['cold']['sustained']),
                 smooth=all(motion['local'][k]<=1.1*motion['cold'][k] for k in ('jerk','fast')))
    return dict(contrast=contrast,first_delta=delta,checks=tests,passed=all(tests.values()))


def main():
    start = process_time()
    old = run.transfer.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),ROOT/'PROTOCOL.md',
             old,*map(Path,json.loads(old.read_text())['pins']),*[run.source(i) for i in range(8)],
             *[run.path(i) for i in range(8)]}
    groups,waits = ({k:[] for k in ROLES} for _ in range(2))
    holds,traces,updates,cpu = [],{},[],0.
    with ProcessPoolExecutor(4) as pool:
        for i,(records,writes,elapsed) in enumerate(pool.map(verify,range(8))):
            for k,r,h in records:
                if h is None:
                    waits[k].append(r)
                else:
                    groups[k].append(r)
                    holds.append(dict(h,role=k))
            traces.update({(r['role'],r['seed']):r for r in sim.play.read(run.path(i))})
            updates.append(writes)
            cpu += elapsed
            print('Replayed',i,flush=True)
    scores = {}
    for k,rows in groups.items():
        scores[k] = stats(rows,waits[k])
        for field,j in [('first',0),('later',1)]:
            scores[k][field] = summary([r for r in rows if r['offer']==j])
        print(k,scores[k]['first'],scores[k]['later'])
    d = dict(statistics=scores,updates=updates,priors=run.archive(),**compare(groups,waits,traces,scores))
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    print(d['checks'],d['cpu'])


if __name__=='__main__':
    main()
