"""CL844. A public image-age posterior from the existing Ready adjustment."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from scipy.special import logsumexp
from . import wrist_rebound_score as optics

ROOT=Path('artifacts/cl844_ready_clock')
SOURCE=optics.study.ROOT/'frames.json.gz'
GRID=np.arange(20.,80.1,2.5)
BASE=-.5*((GRID-50.)/15)**2
BASE-=logsumexp(BASE)


def likelihood(obs,q,lever,filters,lag=0):
    seen=optics.marks(obs)
    if seen is None:
        return np.zeros(len(GRID))
    t,z=seen
    y=-z[:,1]*76./np.median(z[t<0,3])
    y-=y.mean()
    x=np.asarray(q)*optics.study.motion.STEP@lever
    dx=np.diff(x,prepend=x[0])
    tick=np.arange(len(x))/30
    assert t.max()-min(GRID)*.001<=tick[-1]
    cols=[]
    for h in filters:
        model=x+np.convolve(dx,h)[:len(x)]
        r=np.interp(t[None,:]-GRID[:,None]*.001-lag/30,tick,model)
        r-=r.mean(axis=1,keepdims=True)
        scale=np.clip((r@y)/np.maximum(np.sum(r*r,axis=1),1.e-10),.75,1.25)
        rss=np.square(y-r*scale[:,None]).sum(axis=1)
        cols.append(-.5*rss/.5**2)
    return logsumexp(cols,axis=0)-np.log(len(cols))


class Clock:
    def __init__(self,lever,bank):
        self.lever,self.bank=lever,bank
        self.logp=BASE.copy()

    def observe(self,external,wrist,encoders):
        w=optics.wrist(wrist)
        s=optics.side(external,encoders,self.lever,self.bank)
        use=optics.decide(w,s)['joint']
        filters=self.bank if use else [[0.]]
        def estimate(ll,prior=BASE):
            logp=ll+prior
            logp-=logsumexp(logp)
            return logp,float(np.exp(logp)@GRID)
        def evidence(models,lag=0):
            return likelihood(external,encoders,self.lever,models,lag)
        ll=evidence(filters)
        self.logp,carry=estimate(ll,np.logaddexp(self.logp,BASE)-np.log(2.))
        fresh,local=estimate(ll)
        return dict(local=local,carry=carry,rigid=estimate(evidence([[0.]]))[1],
                    shifted=estimate(evidence(filters,4))[1],constant=50.,flex_evidence=use,
                    p=np.exp(fresh).tolist(),continued=np.exp(self.logp).tolist())


def calibrate():
    data=optics.study.panel.sim.play.read(SOURCE)
    clock=Clock(data['lever'],json.loads(optics.study.BANK.read_text()))
    rows=[]
    for r in data['rows']:
        # The archive contains matched alternative camera histories.
        # Select the original measurements in the evaluator as in CL842.
        i=int(r['initial_flex'])
        obs=r['obs']
        prediction=clock.observe(obs[f'side{i}'],obs[f'wrist{i}{i}'],r['q'])
        rows.append(dict(seed=r['seed'],wait=r['wait'],actual=1000*r['age'],**prediction))
    return rows


def grade(rows):
    def stat(part):
        return {k:float(np.mean([abs(r[k]-r['actual']) for r in part]))
                for k in ('local','carry','constant','rigid','shifted')}
    release=[r for r in rows if not r['wait']]
    scores=dict(release=stat(release),wait=stat([r for r in rows if r['wait']]),
                fast=stat([r for r in release if r['actual']==40]),
                slow=stat([r for r in release if r['actual']==60]))
    passed={k:scores['release'][k]<min(8.,scores['release']['shifted']) and
            all(scores[a][k]<scores[a]['constant'] for a in ('fast','slow')) for k in ('local','carry')}
    return dict(scores=scores,passed=passed)


if __name__=='__main__':
    start=process_time()
    rows=calibrate()
    d=grade(rows)
    print(d,'CPU',process_time()-start)
    (ROOT/'calibration.json').write_text(json.dumps(dict(d,rows=rows,sha256=sha256(SOURCE.read_bytes()).hexdigest()),
                                                   indent=2,allow_nan=False)+'\n')
