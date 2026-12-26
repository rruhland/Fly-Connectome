"""CL1372. Compare an opening movement with prior examples using recorded data only."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import rise_forecast as fit

ROOT = Path(__file__).resolve().parents[2]/'artifacts/cl1372_motion_novelty'
BANK = ROOT/'openings.json'


def read(tape,samples,lag=40):
    row = fit.record(tape,samples,lag)
    if not row or len(tape)<4 or tape[3][0]>row['at']+1.e-5:
        return None
    prior = [r for r in tape if r[0]<=row['at']+1.e-5]
    motion = np.r_[np.array([t[1] for t in prior[:3]]).ravel(),
                   np.subtract(prior[-1][2],prior[0][2])]
    if motion.shape!=(12,) or not np.isfinite(motion).all():
        raise ValueError('Invalid opening')
    return dict(row,motion=motion.tolist())


def reference(groups):
    u = np.array([r['motion'] for g in groups for r in g if r])
    labels = np.array([j for j,g in enumerate(groups) for r in g if r])
    if len(set(labels))<2:
        raise ValueError('Need multiple histories')
    d = np.linalg.norm(u[:,None,:]-u[None,:,:],axis=2)
    d[labels[:,None]==labels[None,:]] = np.inf
    scale = float(np.quantile(d.min(axis=1),.9))
    if scale<=0 or not np.isfinite(scale):
        raise ValueError('Degenerate history')
    return dict(motion=u.tolist(),scale=scale)


def weight(relative):
    return 1/(1+(relative/2)**4)


def passive(x):
    # No-work reference. Initial gap in held radii, fixed .60 restitution twice.
    return max(0.,20*(9+4*x[1])-26)*.6**4


class Local:
    def __init__(self,bank):
        self.prior = fit.Memory(bank['w'])
        self.ref = np.array(bank['motion'])
        self.scale = bank['scale']
        self.moves,self.labels = [],[]

    def distance(self,u,moves):
        return np.linalg.norm(np.asarray(moves)-u,axis=1)/self.scale

    def forecast(self,row):
        u = np.array(row['motion'])
        d = float(self.distance(u,self.ref).min())
        w = float(weight(d))
        p = self.prior.predict(row['x'])
        base = passive(row['x'])
        local = mean = base
        if self.moves:
            k = weight(self.distance(u,self.moves))
            local = float((base+k@self.labels)/(1+k.sum()))
            mean = float((base+sum(self.labels))/(1+len(self.labels)))
        p.update(passive=base,local=local,novelty=w*p['frozen']+(1-w)*base,
                 pooled=w*p['frozen']+(1-w)*mean,adapt=w*p['frozen']+(1-w)*local)
        return dict(n=len(self.moves),distance=d,transfer=w,at=row['at'],forecast=p)

    def feedback(self,row):
        if row['label'] is None:
            return
        self.prior.learn(row['x'],row['label'])
        self.moves.append(list(row['motion']))
        self.labels.append(row['label'])


def replay(rows,bank):
    learner = Local(bank)
    for r in rows:
        if not r:
            yield dict(n=len(learner.moves))
            continue
        p = learner.forecast(r)
        learner.feedback(r)
        yield dict(p,observed=r['label'])


def main():
    parser = argparse.ArgumentParser(description=fit.arc.NOTICE)
    parser.add_argument('session',type=Path)
    records = fit.arc.report.records(parser.parse_args().session)
    rows = list(replay((read(*r) for r in records),json.loads(BANK.read_text())))
    if not rows:
        parser.error('No active records')
    print(json.dumps(dict(notice=fit.arc.NOTICE,drops=rows),allow_nan=False,indent=2))


if __name__=='__main__':
    main()
