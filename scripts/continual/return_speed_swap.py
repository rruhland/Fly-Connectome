"""Retrospective matched-history comparison for CL1832. No changes to play."""
from copy import deepcopy
import json

import numpy as np

from . import return_speed_play as task


class Meter(task.learn.Estimator):
    def correct(self,v,prior,dt,method):
        velocity = super().correct(v,prior,dt,method)
        x = task.learn.inputs(v,prior,dt)
        self.log.append((x,v,self.xx.copy(),self.xy.copy(),velocity))
        return velocity


def readings():
    seen,events = {},[]
    for group in range(8):
        model = Meter()
        for slot,r in enumerate(task.base.pair.read(task.ROOT/f'check-{group}.json.gz')['rows']):
            model.log = []
            seen[group,slot] = deepcopy(model)
            assert model.n==r['prior']['carry']
            source = task.path('carry',r['i']) if r['recovery'] else task.origin(r['i'])
            task.replay(task.base.pair.read(source)[0],model,'carry',True)
            for k,(a,b) in enumerate(zip(model.log,r['recovery'].get('carry',[]),strict=True)):
                assert a[-1]==b['velocity']
                events.append((group,slot,a,b['wide'],r['recovery']['reset'][k]['velocity'],
                               r['recovery']['gravity'][k]['velocity']))
    return seen,events


def errors():
    seen,events = readings()
    out = []
    eye = np.eye(2)
    for group,slot,(x,v,xx,xy,predicted),target,reset,gravity in events:
        # Subtract the earlier bank, keeping every update observed in this drop.
        own = seen[group,slot]

        def swap(donor,mass):
            A = xx-own.xx+eye+mass*(donor.xx-eye)
            b = xy-own.xy+mass*donor.xy
            return float(v+np.clip(x@np.linalg.solve(A,b),-.45,.45))

        assert abs(swap(own,1.)-predicted)<1.e-12 and abs(swap(own,0.)-reset)<1.e-12
        others = [seen[i,slot] for i in range(8) if i!=group]
        assert not slot or min(d.n for d in others)>0
        other = [swap(d,1.) for d in others]
        equal = [swap(d,own.n/d.n) if d.n else reset for d in others]
        values = dict(own=predicted,reset=reset,gravity=gravity,other=other,equal=equal)
        loss = {k:float(1000*np.mean(np.abs(np.array(z)-target))) for k,z in values.items()}
        out.append(dict(group=group,slot=slot,count=own.n,target=target,loss=loss))
    return out


def summary():
    rows = errors()
    def avg(eligible):
        return dict(events=len(eligible),groups=len({r['group'] for r in eligible}),
                    mae={k:float(np.mean([r['loss'][k] for r in eligible])) for k in rows[0]['loss']})
    return dict(rows=rows,prior=avg([r for r in rows if r['count']]),
                down=avg([r for r in rows if r['count'] and r['target']<0]),
                restored=avg([r for r in rows if r['slot']==5]))


if __name__=='__main__':
    with (task.ROOT/'swap.json').open('x') as f:
        json.dump(summary(),f,indent=2,allow_nan=False)
        f.write('\n')
