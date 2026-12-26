"""CL1170. Replay the full command histories and separate remount from repeat."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch

from . import remount_play as run
from .remount_play import ROOT,ROLES
from .grip_learning_score import prior,sim,base,control,continuous,old,panel,audit,grip,reserve
from .pose_budget_score import STEP

EVENTS = ('cold','repeat','repeat','remount','new','new','return','restored','hold')


def reference(estimate,previous,cap):
    options = range(-cap,cap+1)
    def feasible(axes):
        return [i for i in options if all(abs(i*STEP-v)<=30*STEP for v in axes)]
    def closest(values):
        return STEP*min(values,key=lambda i:(abs(3*i*STEP+estimate),-i))
    axes = previous[1:4]
    common = feasible(axes)
    pitch = [closest(common)]*3 if common else [closest(feasible([v])) for v in axes]
    return [0.,*pitch,0.]


def check_return(r,parent):
    def pose(a,b,p):
        return reference(a+b,p,18 if r['role']=='wide' else 26)
    with patch.object(old,'reference',pose):
        return old.check_return(r,parent)


def forecast(history,r,model):
    role = 'anchor' if r['role']=='anchor' else 'nearest'
    return continuous.base.forecast(history,dict(r,role=role),model)


def verify(g,study=run,roles=ROLES):
    start = process_time()
    verify_old = continuous.replay.verify
    def replay(*args):
        return verify_old(*args,return_check=check_return)
    with (patch.multiple(prior,run=study,ROLES=roles),patch.object(continuous,'forecast',forecast),
          patch.object(continuous.replay,'verify',replay)):
        records,writes,signals,_ = prior.verify(g)
    rows = sim.play.read(study.path(g))
    checks = {}
    for k in roles:
        history = [r for r in rows if r['role']==k]
        assert bool(sum(writes[k][1:]))==(k!='startup')
        if k!='startup':
            assert all(history[0][f]==rows[0][f] for f in ('prefix','trace','detections'))
        checks[k] = []
        for r in history:
            grip.reference.check_view(r,'blade',[])
            assert r['release_shift']==0.
            if k=='anchor':
                assert r['cue']['method']!='flight'
            assert max(map(abs,r['prefix']['origin']))<=(18 if k=='wide' else 26)*STEP
            checks[k].append(dict(seed=r['seed'],departures=control.departures(r)))
    for k,r,h in records:
        event = EVENTS[8 if h is None else r['offer']]
        r.update(event=event,category=event)
    return records,writes,signals,checks,process_time()-start


def detail(rows):
    return dict(reserve.setup_details(rows),
        error=mean(abs(r['estimate']-r['angle']) for r in rows),
        residual=mean(abs(sum(r['prefix']['origin'])+r['angle']) for r in rows),
        flights=sum(r['cue']['method']=='flight' for r in rows))


def summarize(groups,waits,traces):
    out = {}
    for k,v in groups.items():
        rows = [traces[k,r['seed']] for r in v]
        events = {e:detail([r for r in rows if EVENTS[r['offer']]==e])
                  for e in dict.fromkeys(EVENTS[:-1])}
        levels = {str(b):detail([r for r in rows if r['level']==b]) for b in run.LEVEL}
        score = panel.stats(v,waits[k])
        details = detail(rows)
        assert score['all']['all_active']==details['powered']
        out[k] = dict(score,events=events,levels=levels,summary=details)
    return out


def main():
    start = process_time()
    source = run.control.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',source,Path(run.__file__).with_suffix('.cjs'),
             *map(Path,json.loads(source.read_text())['pins']),*[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = panel.collect(pool.map(verify,range(4)),ROLES)
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    scores = summarize(groups,waits,traces)
    contrasts = {b:audit.compare('grip',b,groups,traces,waits,scores) for b in groups if b!='grip'}
    passed = {k:all(c['checks'].values()) for k,c in contrasts.items()}
    d.update(statistics=scores,contrasts=contrasts,passed=passed)
    base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)
    for k,s in scores.items():
        print(k,s['all'])
    print(d['passed'],d['cpu'])


if __name__=='__main__':
    main()
