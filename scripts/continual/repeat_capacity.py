"""CL772. Offline steady-state bounds around Ready, with no actor imports of this file."""
from itertools import product
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import linprog
from . import crossing_room as room

ROOT=Path('artifacts/cl772_repeat_capacity')
BODIES=list(product((False,True),repeat=2))
LEVELS=(.70,.84)
RULES=('exact','window','smooth')
PHASES=(np.arange(20)+.5)/20
PERIODS=range(6,13)


def plant(flex,swap):
    rig=room.old.rig_for('roll',flex)[0]
    w=room.Account(rig,76701,'drop')
    if swap:
        w.flex.omega*=1.27
    return w


def kernel(period,phases,world,swap):
    # Convert step-on-step references into finite pulse responses. The input
    # at time -j is the same as at -j mod period. Include >=30 decay times.
    count=int(np.ceil(30*30/world.flex.decay))+16
    j=np.arange(-1,count+1)
    ages=(np.asarray(phases)[:,None]+j).ravel()
    matrices=[]
    for v in room.kernels(ages,world,swap):
        diff=np.diff(v.reshape(len(phases),-1,3),axis=1)
        slots=np.zeros((len(phases),period,3))
        for i in range(period):
            slots[:,i]=diff[:,(-i)%period::period].sum(axis=1)
        matrices.append(slots.reshape(len(phases),-1))
    return matrices


def best(tilt,lift,period,smooth):
    first=np.eye(period)-np.roll(np.eye(period),1,axis=0)
    d=np.kron(first,np.eye(3))
    constraints=[d/(8*room.TICK),tilt/1.]
    if smooth:
        constraints.append((d@d)/(8*room.TICK))
    a=np.vstack(constraints)
    u=np.vstack((a,-a))
    # The last decision variable is a lower bound on speed at every phase.
    mat=np.vstack([np.c_[u,np.zeros(len(u))],np.c_[-lift,np.ones(len(lift))]])
    b=np.r_[np.ones(len(u)),np.zeros(len(lift))]
    opt=linprog(np.r_[np.zeros(3*period),-1.],A_ub=mat,b_ub=b,
                bounds=[(-room.LIMIT,room.LIMIT)]*(3*period)+[(0,None)],method='highs')
    assert opt.success and (mat@opt.x-b).max()<1.e-6
    return float(-opt.fun)


def height(period):
    return room.G*(period/30)**2/8


def incoming(period):
    return room.G*period/60


def need(period,e):
    return incoming(period)*(1-e)/(1+e)


def compute(flex,swap,n):
    world=plant(flex,swap)
    grid=np.arange(-10,30)
    tilt,lift=kernel(n,(grid+.5)/20,world,swap)
    v=incoming(n)
    for role in RULES:
        maxima=[]
        for p in range(20):
            section=slice(10+p,11+p) if role=='exact' else slice(p,p+21)
            maxima.append(best(tilt[section],lift[section],n,role=='smooth'))
        m=max(maxima)
        yield dict(flex=flex,swap=swap,n=n,rule=role,rise=height(n),speeds=maxima,
                   least_e=(v-m)/(v+m),counts={str(e):sum(x>=need(n,e) for x in maxima) for e in LEVELS})


def summarize(rows):
    return [dict(n=n,rule=k,height=1000*height(n),need=[1000*need(n,e) for e in LEVELS],
                 top=[1000*max(r['speeds']) for r in rows if r['n']==n and r['rule']==k],
                 phases=[[r['counts'][str(e)] for r in rows if r['n']==n and r['rule']==k] for e in LEVELS])
            for n in PERIODS for k in RULES]


if __name__=='__main__':
    start=process_time()
    rows=[r for f,s in BODIES for n in PERIODS for r in compute(f,s,n)]
    stats=summarize(rows)
    (ROOT/'results.json').write_text(json.dumps(dict(scores=stats,records=rows),indent=2,allow_nan=False)+'\n')
    for r in stats:
        print(r['n'],r['rule'],np.round(r['need']).astype(int),np.round(r['top']).astype(int),r['phases'])
    print('CPU',process_time()-start)
