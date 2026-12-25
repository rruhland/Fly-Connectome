"""Shared replay of paired, short CL985 roll-control trials from two camera views."""
import json
import math
import subprocess
from time import process_time
from unittest.mock import patch

from . import cross_view as run
from .cross_view_score import sim,job,trial,PRIOR,score,motor,rebuild_edges,check,roll


def verify(g,study,forecast):
    """Verify every edge and estimate and replay each distinct physical run once."""
    ROLES = study.ROLES
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = iter(sim.play.read(study.path(g)))
    cost = json.loads(job.pair.host.CAL.read_text())['cutoff_ms']
    prior = json.loads(trial.prior.STATE.read_text())
    fallback = json.loads(run.learn.MODEL.read_text())['fallback']
    model = json.loads(run.pivot.SOURCE.read_text())['model']
    slope = json.loads(PRIOR.read_text())['slope']
    mech = 'alternate' if job.run.alternate(g) else 'original'
    forward = score.audit.prior.verify

    def short(*args):
        with patch.object(sim.motor.long_offer,'LAST',59):
            return forward(*args)

    data = []
    previous = []
    history = {k:[] for k in ROLES}
    with (patch.multiple(job,STATE=trial.prior.STATE,bind=lambda engine,g,k:motor.policy(engine,g,'retain')),
          patch.object(score.audit.prior,'verify',short),
          patch.object(score.timing.face_response,'packets',lambda r:score.timing.packets(r,cost)),
          job.run.study.control.ceiling.original(motor.SCRIPT) as engine,
          subprocess.Popen(['node',str(score.audit.PLANT),mech],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                           text=True) as actuator):
        for (key,level,angle,j),place,wrist,offset in study.offers(g):
            batch = {k:next(rows) for k in ROLES}
            seen = {}
            checked = {}
            with run.view(g,key,place,wrist,offset):
                obs = run.observe(key,level,angle)
                default = fallback[0]+fallback[1]*obs['x'][0]+fallback[2]*obs['x'][1] if obs['x'] else 0.
                edges = rebuild_edges(obs,previous,model)
                previous.append(obs)
                for k,r in batch.items():
                    assert k==r['role'] and r['seed']==key['seed'] and edges==r['edges']
                    expected = forecast(history[k],edges,k,default)
                    cue = r['cue']
                    assert expected.keys()==cue.keys()
                    for name,x in expected.items():
                        if isinstance(x,float):
                            assert math.isclose(x,cue[name],abs_tol=1e-12,rel_tol=0.)
                        else:
                            assert x==cue[name]
                    assert cue['estimate']==r['estimate']
                    tag = min(11,max(-11,math.floor(-r['estimate']*4096/1080+.5)))
                    assert r['prefix']['origin']==[0.,*([tag*360/4096]*3),0.]
                    ref = seen.setdefault(tag,r)
                    assert r['source']==ref['role']
                    assert all(r[f]==ref[f] for f in ('prefix','trace','contacts','detections'))
                    virtual = dict(r,estimate=None,prefix=dict(origin=[0.]*5,prep=[dict(issued=[0.]*5)]))
                    lesson = check.check_lesson(virtual,slope)
                    assert lesson['drift']==r['drift']
                    if level is None:
                        assert lesson['adjusted'] is None
                    history[k].append(r)
                    if tag not in checked:
                        score.timing.timing(r,cost)
                        case = key,level,angle,j,cue['estimate']
                        metric,hold = score.evaluate(r,case,k,engine,actuator,g)
                        metric.update(prediction=score.posterior(r,'broad',prior,True),
                                      roll=roll.verify_roll(dict(r,role='retain')))
                        checked[tag] = metric,hold
                    metric,hold = checked[tag]
                    metric = dict(metric,cue=cue,drift=r['drift'],seen_wrist=bool(obs['x']),
                                  seen_side=obs['visual'] is not None)
                    if hold is not None:
                        hold = dict(hold,role=k)
                        metric.update(role=k,estimate=cue['estimate'])
                    data.append((k,metric,hold))
    assert actuator.returncode==0 and next(rows,None) is None
    return data,process_time()-start
