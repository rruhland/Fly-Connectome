"""CL1321. Reconstruct every lateral calibration from earlier camera records."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import landing_bias as run,sliding_switch_score as reference
from .landing_bias import ROOT,ROLES
from .sliding_switch_score import sim,report,base

original = reference.original.height.forecast


def forecast(history,r,model):
    audit = reference.original
    if r['role']=='nearest':
        return original(history,r,model)
    cue = audit.panel.continuous.base.forecast(history,dict(r,role='anchor'),model)
    lessons = []
    if r['role']=='online':
        for h in history:
            p = audit.replay.pitch(h)
            v = run.lens.sim_landmarks(h['detections'])
            if v and p is not None and h['cue']['method']=='relative':
                lessons.append(np.rad2deg(20*v['drift_r']/v['interval_ms']/3.)-p-h['cue']['visual'])
    shift = float(np.clip(sum(lessons)/(1+len(lessons)),-3.,3.))
    return dict(cue,visual=cue['estimate'],bias=shift,estimate=cue['estimate']+shift)


def verify(g):
    from . import throw_probe_score as checks
    old = checks.check_lesson
    def replay(row,slope):
        # The standard verifier reconstructs the optical lesson independently
        # and skips the observer that collected the low pair in generation.
        result = old(row,slope)
        run.play.throw.learn(row['detections'],slope)
        return result
    with (patch.object(checks,'check_lesson',replay),patch.multiple(reference,run=run,ROLES=ROLES),
          patch.object(reference.original.height,'forecast',forecast)):
        return reference.verify(g)


def measure(rows,traces,name):
    raw = [traces[name,r['seed']] for r in rows]
    speeds = [r['contacts'][0]['outgoing'][1] for r in raw if r['contacts']]
    pairs = [run.lens.sim_landmarks(r['detections']) for r in raw]
    return dict(**base.count(rows),n_speed=len(speeds),mean_abs_vy=float(np.mean(np.abs(speeds))),
                lows=sum(p is not None for p in pairs),drift=[p['drift_r'] if p else None for p in pairs],
                two=sum(len(r['contacts'])>=2 for r in raw),three=sum(len(r['contacts'])>=3 for r in raw),
                bias=[r['cue'].get('bias') for r in raw])


def main():
    earlier = report.earlier
    src = run.prior.ROOT/'results.json'
    prev = ROOT.parent/'cl1320_drift_authority/results.json'
    files = {Path(__file__),Path(run.__file__),src,prev,Path(reference.__file__),Path(__file__).with_name('throw_probe_score.py'),ROOT/'PROTOCOL.md',
             *map(Path,json.loads(src.read_text())['pins']),*map(Path,json.loads(prev.read_text())['pins']),
             *[run.path(g) for g in range(4)]}
    with ProcessPoolExecutor(4) as pool:
        groups,waits,holds,d,cpu = earlier.panel.panel.collect(pool.map(verify,range(4)),ROLES)
    start = process_time()
    traces = {(r['role'],r['seed']):r for g in range(4) for r in sim.play.read(run.path(g))}
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        d['statistics'] = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in d['statistics'].items():
        rows = groups[name]
        s['rooms'] = [measure([r for r in rows if r['group']==g],traces,name) for g in range(4)]
        s['phases'] = {k:measure([r for r in rows if r['offer'] in when],traces,name) for k,when in
                       dict(first=[0],second=[1],changed=[3,4,5],restored=[6,7],all=range(8)).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        print(name,s['all'],s['sustained'])
        print([(r['hits'],r['two'],r['three'],round(r['mean_abs_vy'],3)) for r in s['rooms']])
    d['contrasts'] = {k:earlier.study.prior.audit.matched.contrast('online',k,groups,traces,waits)
                      for k in ROLES[1:]}
    earlier.base.save(ROOT,files,d,groups,waits,holds,cpu+process_time()-start)


if __name__=='__main__':
    main()
