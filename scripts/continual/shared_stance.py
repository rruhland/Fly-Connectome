"""CL1112. Minimize expected travel to the nearest viable movement."""
from pathlib import Path
from time import process_time
import numpy as np
from . import stance_bank as bank,joint_pace as pace
from .stance_bank import ROOT,vision,prior,load,digest,worker,engine

PREDICT = ('carry','fixed','cold','scrambled')
POSTURES = ('usual','mixed','learned')


def cost(gap,duration,cap,error):
    allowed = np.maximum(1.,duration)[...,None]*cap
    deficit = np.maximum(0.,abs(gap)-allowed)
    return error+np.square(deficit/.07).sum(-1)+.25*np.square(gap/allowed).sum(-1)


def fit_pose(options,leads,cap,limits,initial):
    # At a trial posture choose the best alternative per example. Saturate
    # very large losses so a few impossible targets cannot dominate.
    def score(p):
        scores = cost(options[:,:,:5]-p,options[:,:,10]+leads[:,None]-6,cap,options[:,:,11])
        return np.log1p(scores.min(1)).mean()
    def refine(start):
        p = start.copy()
        for step in (.4,.2,.1,.05,.025,.0125):
            for axis in range(5):
                lo,hi = limits[1:,axis]
                candidates = p+np.array([0,-1,1,-2,2,-3,3])[:,None]*step*np.eye(5)[axis]
                candidates[:,axis] = np.clip(candidates[:,axis],lo,hi)
                p = candidates[np.argmin([score(q) for q in candidates])]
        return p
    return min(map(refine,initial),key=score)


def pick(options,ref,velocity,cap,lead=0):
    delta = options[:,:5]-ref-1.5*velocity
    duration = options[:,10]+lead-(6. if lead else 5.5)
    i = np.argmin(cost(delta,duration,cap,options[:,11]))
    return int(i),delta[i]/max(1.,duration[i])


def approach(r,position,cap):
    i,rate = pick(r['options'],position,np.zeros(5),cap,r['lead'])
    return rate


def command(r,ref,limits,cap,rate=None,early=False):
    """The early diagnostic knows the future cue. Learned prefixes need only rate."""
    if early:
        rate = approach(r,ref,cap)
    n = r['lead']
    if rate is None:
        rate = np.zeros(5)
    controls,q,v = pace.begin(rate,n,ref,limits)
    i,_ = pick(r['options'],q,v,cap)
    goal = r['options'][i]
    code = np.r_[goal[:5]-q+4*goal[5:10],goal[5:10],0.]
    tape = pace.finish(code,goal[10],q,q,v,limits)
    return np.vstack([controls,tape]),i


def data(files):
    rows,cpu = [],0.
    files.update(Path(m.__file__) for m in (bank,vision,pace))
    for slot in range(4):
        d = load(ROOT/f'moves-{slot}.json.gz',files)
        cpu += d['cpu']
        rows.extend(d['rows'])
        for k,v in d['pins'].items():
            assert digest(k)==v
            files.add(Path(k))
    assert len(rows)==len({(r['game'],r['leg']) for r in rows})==272
    rows.sort(key=lambda r:(r['game'],r['leg']))
    for r in rows:
        r['options'] = np.array(r['options'])
        r['key'] = np.array(r['key'])
    return rows[:159],rows[159:],cpu


def learn(practice,tests,cap,limits,mixed):
    assert max(r['game'] for r in practice)<24<=min(r['game'] for r in tests)
    usual = np.array(practice[0]['ref'])
    learned = fit_pose(np.stack([r['options'] for r in practice]),np.array([r['lead'] for r in practice]),
                       cap,limits,[usual,mixed])
    earlier = [(r['key'],approach(r,learned,cap)) for r in practice]
    recent,records = [],[]
    for r in tests:
        estimates = {}
        for k in PREDICT:
            history = earlier if k=='fixed' else recent if k=='cold' else earlier+recent
            estimates[k] = vision.predict(history,r['key'],k=='scrambled').tolist()
        y = approach(r,learned,cap)
        records.append(dict(id=r['id'],leg=r['leg'],rates=estimates,label=y.tolist()))
        recent.append((r['key'],y))
    return dict(mixed=mixed.tolist(),learned=learned.tolist()),records


def main():
    start = process_time()
    files = {Path(__file__),engine.motor.BANK,Path(engine.motor.__file__)}
    practice,tests,cpu = data(files)
    limits = engine.motor.Motor(False).limits[:,:5]
    cap = np.array(load(prior.ROOT/'results.json',files)['cap'])
    mixed = np.array(load(prior.POSTURES,files)['frozen'])
    poses,records = learn(practice,tests,cap,limits,mixed)
    print(poses)
    print({k:np.mean([np.linalg.norm(np.subtract(r['rates'][k],r['label'])) for r in records]) for k in PREDICT})
    worker._write(ROOT/'lesson.json',dict(poses=poses,cap=cap.tolist(),records=records,cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    main()
