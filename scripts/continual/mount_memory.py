"""CL027. Motor bank retrieval using only the played action's reward."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import stand
from .stand import braking, digest, read

ROOT = Path('artifacts/cl027_mount_memory')
PLAN = ROOT/'PROTOCOL.md'
ROLES = ('carry','wins','mistakes','mixture','clamp','stand','informed','cold','primary')


class Recall:
    def __init__(self,p,role):
        self.role = role
        self.p = p
        self.belief = np.array([.5,.5])
        self.cold = np.ones((2,p.shape[1]))

    def choose(self,known=None):
        if self.role=='cold':
            return int((self.cold[1]/self.cold.sum(0)).argmax())
        if self.role=='primary':
            return 0
        if self.role=='informed':
            assert known in (0,1)
            return int(self.p[known].argmax())
        if self.role in ('clamp','stand'):
            return int(self.p[int(self.role=='stand')].argmax())
        self.belief = .8*self.belief+.1
        return int((self.belief@self.p).argmax())

    def observe(self,j,win):
        if self.role=='cold':
            self.cold[int(win),j] += 1.
        if self.role in ('carry','wins' if win else 'mistakes'):
            self.belief *= self.p[:,j] if win else 1.-self.p[:,j]
            self.belief /= self.belief.sum()


def sequence(p,awards,order,role):
    agent = Recall(p,role)
    choices,belief = [],[]
    for t,body in enumerate(order):
        j = agent.choose(body if role=='informed' else None)
        choices.append(j)
        belief.append(float(agent.belief[1]))
        agent.observe(j,bool(awards[body,t,j]))
    return np.array(choices),belief


def grade(p,y,stable,order):
    test = np.arange(len(order))
    def play(role):
        choices,belief = sequence(p,y,order,role)
        return dict(choices=choices.tolist(),belief=belief,
                    wins=y[order,test,choices].tolist(),stable=stable[order,test,choices].tolist())
    results = {role:play(role) for role in ROLES}
    for row in results.values():
        row['blocks'] = np.array(row['wins']).reshape(-1,5).sum(1).tolist()
        row['count'] = sum(row['wins'])
        row['paired'] = sum(row['stable'])
        for role in ('informed','primary','mixture'):
            a,b = np.array(row['wins']),np.array(results[role]['wins'])
            row['vs_'+role] = dict(gained=np.flatnonzero(a&~b).tolist(),lost=np.flatnonzero(b&~a).tolist())
    return results


def report():
    files = [PLAN,Path(__file__),braking.DATA,stand.DATA,braking.ROOT/'cases.json',stand.ROOT/'cases.json']
    cases = read(braking.ROOT/'cases.json')['rows']
    assert not {r['launch'] for r in cases[:14]}&{r['launch'] for r in cases[14:]}
    with np.load(braking.DATA) as a,np.load(stand.DATA) as b:
        y = np.stack([d['win'][:,:64] for d in (a,b)])
        stable = np.stack([d['stress'][:,:64].all(2) for d in (a,b)])
    assert not (stable&~y).any() and y.shape==(2,34,64)
    p = (1.+y[:,:14].sum(1))/16.
    results = {}
    for i,body in enumerate(('clamp','stand')):
        order = np.full(20,i)
        results[body] = grade(p,y[:,14:],stable[:,14:],order)
        order[5:15] = 1-i
        results[body+'_switch'] = grade(p,y[:,14:],stable[:,14:],order)
    x = results['stand']['stand']
    good = (x['count']>=10 and x['paired']>=max(8,results['stand']['primary']['paired']+4)
            and min(np.asarray(x['stable']).reshape(2,-1).sum(1))>=3)
    both = [results[k] for k in ('clamp_switch','stand_switch')]
    pool = {k:dict(wins=sum(r[k]['count'] for r in both),paired=sum(r[k]['paired'] for r in both),
                   revisit=sum(r[k]['blocks'][-1] for r in both)) for k in ROLES}
    memory = (pool['carry']['wins']>=max(pool[r]['wins'] for r in ('clamp','stand','mixture'))+2
              and pool['carry']['wins']>max(pool[r]['wins'] for r in ('wins','mistakes','cold'))
              and pool['carry']['paired']>=pool['mixture']['paired']
              and pool['carry']['revisit']>=pool['informed']['revisit']-1)
    return dict(bank=p.tolist(),rows=results,pool=pool,default_pass=bool(good),recall_pass=memory,
                pins={str(f):digest(f) for f in files})


if __name__=='__main__':
    t = process_time()
    out = report()
    print('cpu',process_time()-t)
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out['default_pass'],out['recall_pass'])
    for k,v in out['rows'].items():
        print(k,{r:(d['count'],d['paired'],d['choices'][0]) for r,d in v.items()})
    print(out['pool'])
