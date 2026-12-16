"""CL383. Paired transfer after sparse randomized practice credit."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import earned_vote as skill,motor_neighborhood as motor
from . import single_lesson_trials as trial,lesson_repeat as practice
from .motor_neighborhood import digest,_read,_write

ROOT = Path('artifacts/cl383_earned_vote')
SEEDS = (383,384,385)
ROLES = ('imitation','center','median')+tuple(f'{k}{s}' for s in SEEDS for k in ('learn','reverse','wrong'))
FOLDERS = (practice.cap.ROOT,practice.ROOT)


def train(rows,seed):
    rng = np.random.default_rng(seed)
    model,wrong = skill.Reliability(),skill.Reliability()
    log = []
    for r in rows:
        sources = r['sources']
        chosen = int(rng.integers(len(sources)))
        other = (chosen+int(rng.integers(1,len(sources))))%len(sources)
        legal = bool(r['outcomes'][chosen]['side'])
        before = model.read()[sources]
        model.observe(sources,chosen,legal)
        wrong.observe(sources,other,legal)
        log.append(dict(id=r['id'],chosen=chosen,other=other,legal=legal,prior=before.tolist()))
    return model.read(),wrong.read(),log


def fit(files):
    d = trial.load(motor.ROOT/'results.json.gz',files)
    models = {}
    logs = {}
    for s in SEEDS:
        a,b,log = train(d['rows'],s)
        models.update({f'learn{s}':a,f'reverse{s}':-a,f'wrong{s}':b})
        logs[str(s)] = log
    return models,logs,{r['id'] for r in d['rows']}


def inputs(files,slot,excluded):
    folder = FOLDERS[slot]
    rows = trial.load(folder/'live-0.json.gz',files)['rows']
    path = folder/'cuts-0.npz'
    files.add(path)
    assert all(r['id'] not in excluded for r in rows)
    with np.load(path) as cuts:
        ids = [i for i,r in enumerate(rows) if not r.get('absent')]
        if 'index' in cuts:
            np.testing.assert_array_equal(ids,cuts['index'])
        for j,i in enumerate(ids):
            yield i,rows[i],{k:cuts[k][j] for k in cuts.files if k!='index'}


def cases(arm,slot,files):
    files.update(Path(m.__file__) for m in (skill,motor,motor.center,motor.job,practice))
    files.add(Path(__file__))
    models,_,avoid = fit(files)
    p = trial.actor.Player(arm,'imitate')
    m = motor.job.motor.Motor(False)
    shift = motor.job.load_shift()
    for i,r,s in inputs(files,slot,avoid):
        ref = trial.job.initial(p,r)
        u = trial.job.commands(p,ref,p.z,0.)
        req = r['req']
        t = req['tick']
        n = min(46,req.get('recovery',t+46)-t,len(r['actions'])-t)
        np.testing.assert_array_equal(u[:n],np.array(r['actions'][t:t+n])[:,:5])
        _,x,q,b = r['obs'][t]
        h = dict(x=x,q=q,ref=b)
        assert req['estimate']==[0.,0.]
        g = motor.requests(m,arm,shift,h,req)
        sources = m.params['source'][g[0]].tolist()
        choices = motor.commands(m,h,g)
        actions = dict(imitation=u,center=choices[0],median=choices[5])
        for k,w in models.items():
            actions[k] = skill.command(choices[:5],w[sources])
        yield i,s,r,np.stack([actions[k] for k in ROLES]),[dict(sources=sources)]


def run(slot):
    def load(path):
        if path==ROOT/f'live-{slot}.json.gz':
            return _read(FOLDERS[slot]/'live-0.json.gz')
        return _read(path)
    with patch.multiple(trial,ROOT=ROOT,ROLES=ROLES,ANGLES=[0.,0.],cases=cases,_read=load):
        trial.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
