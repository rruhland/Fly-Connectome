"""CL1075. Execute scaled table readouts using the body learned during bouncing."""
import json
from pathlib import Path
import resource
from statistics import mean
import subprocess
from time import process_time
import numpy as np

from . import unbroken_response as play,response_persistence as panel,motion_quality
from .unbroken_response import study
from .position_response import desk,digest

ROOT = Path('artifacts/cl1075_table_reach')
SCRIPT = Path(__file__).with_suffix('.cjs')
STEP = desk.STEP


def requests(files):
    path = panel.ROOT/'current/live-1.json.gz'
    files.add(path)
    motor = panel.motor
    files.update(Path(m.__file__) for m in (motor,motor.train,motor.motor,panel.source.engine.motor))
    bank,excluded,_ = motor.train.training(files)
    limits = panel.source.engine.motor.Motor(False).limits
    goals,ids = [],[]
    for g in panel.worker._read(path)['games']:
        first = g['requests'][0]
        ids.append(g['points'][0]['card']['id'])
        assert ids[-1] not in excluded
        # No observations after the first stroke cue.
        home = np.array(g['points'][0]['obs'][0][3])
        u = motor.motor.read(bank,np.array(first['choice']['f'][:6]),home,limits)
        rounded = np.floor(5*u[:,1:4].reshape(23,2,3).sum(axis=1)+.5)
        pos = np.zeros(3)
        goal = []
        for delta in rounded:
            pos = np.clip(pos+delta,-34,34)
            goal.append((pos*STEP).tolist())
        goals.append(goal+[goal[-1]]*8)
    return goals,ids


def session(g,files):
    p = play.path(g)
    files.add(p)
    records = [r for r in panel.worker._read(p) if r['role']=='carry' and r['level'] is not None]
    rows = []
    for r in records:
        rows.extend(r['warm']+r['idle']+r['prefix']['prep'])
        if not r['offer']:
            stop = len(rows)
        rows.extend(r['trace'])
    return dict(alternate=play.play.job.run.alternate(g),sign=records[0]['sign'],stop=stop,
                rows=[dict(u=t['issued'],q=study.readout(t)['q']) for t in rows])


def measure(target,row):
    q = np.array(row['q'])
    u = np.vstack((np.zeros(3),row['u']))
    assert len(q)==len(u)==len(target)+1 and np.max(abs(u))<=34*STEP
    assert np.max(abs(np.diff(u,axis=0)))<=8*STEP
    err = abs(q[1:]-target)
    turns = np.zeros_like(err,dtype=bool)
    for j,x in enumerate(np.diff(target,axis=0,prepend=np.zeros((1,3))).T):
        i = np.flatnonzero(x)
        turns[i[1:][np.diff(np.sign(x[i]))!=0],j] = True
    metrics = dict(early=float(err[:6].mean()),all=float(err.mean()),hold=float(err[-8:].mean()),
                   reversal=float(err[turns].mean()) if turns.any() else None)
    for name,v in [('actual',q),('issued',u)]:
        d = motion_quality.score(np.arange(len(v))/30,v,desk.AXES)['arm']
        for k in ('path_deg','reversals','jerk_per_speed','speed'):
            metrics[name+'_'+k] = d[k]
    return metrics


def summarize(rows):
    def summarize_role(key):
        return {m:mean(r[key][m] for group in rows for r in group if r[key][m] is not None)
                for m in rows[0][0][key] if any(r[key][m] is not None for group in rows for r in group)}
    return {k:summarize_role(k) for k in rows[0][0]}


def grade(rows,sessions):
    scores = summarize(rows)
    orders = [summarize([r for r,s in zip(rows,sessions,strict=True) if s['alternate']==flag])
              for flag in (False,True)]
    contrasts = {}
    for k in scores:
        gains = [mean(r[k]['all']-r['carry']['all'] for r in group) for group in zip(*rows,strict=True)]
        delta = [order[k]['all']-order['carry']['all'] for order in orders]
        omit = mean(sorted(gains)[:-1])
        contrasts[k] = dict(omit=omit,gains=gains,orders=delta,passed=min(omit,*delta)>0.)
    return dict(scores=scores,orders=orders,contrasts=contrasts,
                passed=all(contrasts[k]['passed'] for k in ('table','other','prepared')))


def main():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',SCRIPT,Path(__file__),study.corrected.STATE,play.ROOT/'results.json',
             Path(study.__file__),Path(play.__file__),Path(motion_quality.__file__),Path(desk.__file__)}
    goals,ids = requests(files)
    sessions = [session(i,files) for i in range(4)]
    arms = json.loads(study.corrected.STATE.read_text())
    data = dict(initial=arms['broad'],generic=study.body.prior(arms,'cold'),targets=goals,sessions=sessions)
    out = json.loads(subprocess.check_output(['node',SCRIPT],input=json.dumps(data),text=True))
    files.update(map(Path,out['files']))
    rows = [[{k:measure(goal,r) for k,r in result.items()}
             for goal,result in zip(goals,group,strict=True)] for group in out['trials']]
    result = grade(rows,sessions)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    result.update(rows=rows,ids=ids,goals=goals,alternate=[r['alternate'] for r in sessions],node=out['node'],
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files},
                  cpu=process_time()-start+usage.ru_utime+usage.ru_stime)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k,r in result['scores'].items():
        print(k,*[round(x,4) for x in r.values()],result['contrasts'][k]['passed'])
    print(result['passed'],result['cpu'])


if __name__=='__main__':
    main()
