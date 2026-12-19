"""CL604. A writable intersection of travel constraints on a shared posture."""
from pathlib import Path
import numpy as np

ROOT = Path('artifacts/cl604_ready_set')
ROLES = ('usual','first','low','frozen','online')


class Memory:
    def __init__(self,limits):
        stride,lo,hi = limits
        self.rate = stride*.8
        self.lo,self.hi = lo.copy(),hi.copy()
        self.left,self.right = lo.copy(),hi.copy()
        self.n = 0

    def write(self,goal,ticks):
        if ticks<0 or not np.isfinite(goal).all():
            raise ValueError('Invalid movement constraint')
        width = ticks*self.rate
        self.left = np.maximum(self.left,goal-width)
        self.right = np.minimum(self.right,goal+width)
        self.n += 1

    def read(self):
        return np.clip((self.left+self.right)*.5,self.lo,self.hi)

    def gap(self,start,goals,ticks):
        return float((np.abs(goals-start)/self.rate).max(axis=1).min()-ticks)


def observed(p,saved):
    previous = 0
    obs = p['obs']
    for t,(j,r) in sorted(saved.items()):
        if r['tick']!=t:
            continue
        if j:
            credit = next(k for k in range(previous+1,t+1) if obs[k][0])
            first = next(k for k in range(credit,t+1) if obs[k][1] and obs[k][1][4]<-.85)
            count = 0
            for decision in range(credit,t+1):
                x = obs[decision][1]
                count = count+1 if x and x[4]<-.85 else 0
                if count==3:
                    break
            end = t+round(r['clock'])-5
            f = r['choice']['f']
            won = j<p['offers']-1
            assert not won or end<len(obs)
            yield dict(uid=p['card']['id'],leg=j,first=first,decision=decision,credit=credit,end=end,
                       won=won,steep=f[5]<-.7,side=f[0]>0,initial=np.array(obs[credit][3]),
                       waiting=np.array(obs[decision][3]),early=np.array(obs[first][3]),
                       goal=np.array(obs[end][3]) if won else None)
        previous = t


def score(case,bank,low,frozen,online):
    a = case
    t = a['decision']
    at = a['end']
    result = {k:v for k,v in a.items() if not isinstance(v,np.ndarray) and k!='goal'}
    choices = bank[(bank[:,0]>0)==a['side']] if not a['won'] else a['goal'][None]
    starts = {'usual':a['waiting'],'first':a['early']}
    width = (t-a['credit'])*online.rate
    for k,obj in [('low',low),('frozen',frozen),('online',online)]:
        starts[k] = np.clip(obj.read(),a['initial']-width,a['initial']+width)
    result['gaps'] = {k:online.gap(v,choices,at-(a['first'] if k=='first' else t)) for k,v in starts.items()}
    if a['won']:
        online.write(a['goal'],at-t)
    return result
