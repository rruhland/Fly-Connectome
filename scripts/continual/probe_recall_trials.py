"""CL391. Bounded direct corrections read from persistent sensory memory."""
from pathlib import Path
from time import perf_counter_ns
import sys
from unittest.mock import patch
import numpy as np
from . import probe_recall_capture as capture
from .probe_recall_capture import archive,agent,source,fit,ROOT,_read,_write,digest

trial = archive.trial
motor = archive.motor
ROLES = ('imitation','ordinary',*agent.ROLES,'empty','long','exact')


def controllers(files):
    path = fit.ROOT/'fit.json.gz'
    data = trial.load(path,files)
    ref = trial.load(source.ROOT/'results.json',files)['rows']['prior']['counts']
    return {k:agent.Recall(ref,[r['counts'] for r in data['examples']]) for k in (*agent.ROLES,'long')}


def cases(arm,slot,files):
    files.update(Path(m.__file__) for m in (archive,agent,agent.base,motor,motor.center,
                 motor.job,capture,source,source.probe,fit))
    files.add(Path(__file__))
    models = controllers(files)
    rows = trial.load(ROOT/f'capture-{slot}.json.gz',files)['rows']
    imitator = trial.actor.Player(arm,'imitate')
    m = motor.job.motor.Motor(False)
    shift = motor.job.load_shift()
    prior = []
    for i,((index,r,s),probe) in enumerate(zip(capture.population(slot,files),rows,strict=True)):
        assert r['id']==probe['id']
        ref = trial.job.initial(imitator,r)
        original = trial.job.commands(imitator,ref,imitator.z,0.)
        req = r['req']
        _,x,q,b = r['obs'][req['tick']]
        h = dict(x=x,q=q,ref=b)
        assert req['estimate']==[0.,0.]
        nominal = motor.commands(m,h,motor.requests(m,arm,shift,h,req))[5]
        commands = dict(imitation=original,ordinary=nominal)
        complete = i%4==0
        public = probe['long']['counts'][:33] if complete else probe['short']['counts'][:5]
        start = perf_counter_ns()
        estimated = {'soft':models['soft'].read(public,'soft')}
        elapsed = perf_counter_ns()-start
        estimated.update({k:models[k].read(public,k) for k in agent.ROLES[1:]})
        # The longer observation and true transformation remain confined to
        # diagnostic controls and physical application of each issued command.
        estimated['long'] = models['long'].read(probe['long']['counts'][:33],'soft')
        sign,true = capture.change(slot,i)
        assert sign==probe['sign']
        np.testing.assert_array_equal(true,probe['actual'])
        estimated.update(empty=np.eye(5),exact=true)
        for k,mat in estimated.items():
            sent = source.probe.issue(nominal,mat)
            commands[k] = np.clip(sent@true.T,-.8,.8)
        meta = dict(full=complete,history=len(prior),seen=prior.count(sign),setting=sign,
                    maps={k:v.tolist() for k,v in estimated.items()},elapsed=elapsed)
        if complete:
            prior.append(sign)
        yield index,s,r,np.stack([commands[k] for k in ROLES]),[meta]


def run(slot):
    def load(path):
        if path==ROOT/f'live-{slot}.json.gz':
            return _read(archive.FOLDERS[slot]/'live-0.json.gz')
        return _read(path)
    with patch.multiple(trial,ROOT=ROOT,ROLES=ROLES,ANGLES=[0.,0.],cases=cases,_read=load):
        trial.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
