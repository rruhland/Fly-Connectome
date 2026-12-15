"""CL129. Learn two response curves from the selected shot's public outcome."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import half_table_score as source
from .half_table_score import MOVES,PRACTICE,ROLES,_read,_write,digest

ROOT = Path('artifacts/cl129_goal_response')


def design(forecast):
    feature = np.clip((forecast[:,[0,3,1]]-[0.,0.,1.1])/[.25,1.,.2],-2.,2.)
    value = np.broadcast_to(np.array(MOVES,dtype=float),(len(feature),len(MOVES)))
    x = np.broadcast_to(feature[:,None,:],(*value.shape,3))
    common = np.stack((np.ones_like(value),value),axis=2)
    return (np.concatenate((common,value[:,:,None]**2,x,value[:,:,None]*x),axis=2),
            np.concatenate((common,x),axis=2))


class Response:
    def __init__(self):
        self.a = [np.eye(n)*4 for n in (9,5)]
        self.b = [np.zeros(n) for n in (9,5)]

    def observe(self,x,goal,legal,target):
        assert legal or not target
        self.a[0] += np.outer(x[0],x[0])
        self.b[0] += x[0]*(float(legal)-.5)
        if legal:
            self.a[1] += np.outer(x[1],x[1])
            self.b[1] += x[1]*(goal if target else -goal)

    def choose(self,x,goal):
        survival = np.clip(.5+x[0]@np.linalg.solve(self.a[0],self.b[0]),0.,1.)
        signed = np.clip(x[1]@np.linalg.solve(self.a[1],self.b[1]),-1.,1.)
        return int(np.argmax(survival*(1.5+.5*goal*signed)))


def play(role,x,plans,first,ids,goals,read):
    models = {}
    actions = []
    for t,i in enumerate([*PRACTICE,*ids]):
        pos = t-len(PRACTICE)
        practice = pos<0
        if practice and role in ('cold','reset'):
            continue
        goal = first if practice else goals[pos]
        key = goal if role=='independent' else 0
        if key not in models or role=='reset' and pos>0 and goal!=goals[pos-1]:
            models[key] = Response()
        net = models[key]
        if practice:
            j = plans[t]
        else:
            j = net.choose((x[0][i],x[1][i]),goal)
            actions.append(j)
        legal,target = read(i,j,goal)
        if (role=='frozen' and not practice or role=='legal' and not legal or role=='illegal' and legal):
            continue
        net.observe((x[0][i,j],x[1][i,j]),goal,legal,target)
    return actions


def panel(y,x,plans,ids,orig):
    orders = []
    def read(i,j,goal):
        outcome = y[i,0,j]
        return bool(outcome),bool(outcome==goal)
    plain = tuple(v.copy() for v in x)
    plain[0][:,:,3:] = 0.
    plain[1][:,:,2:] = 0.
    for first,earlier in zip((-1,1),orig['orders'],strict=True):
        goals,block = np.array(earlier['goals']),np.array(earlier['block'])
        methods = {}
        for role in (*ROLES,'plain','simple'):
            if role=='simple':
                seq = [MOVES.index(-int(g)) for g in goals]
            else:
                seq = [play(role,plain if role=='plain' else x,p,first,ids,goals,read) for p in plans]
            methods[role] = source.grade(seq,y[ids],goals,block)
        for label,prev in [('counts','shared'),('ordinary','0')]:
            methods[label] = earlier['methods'][prev]
        orders.append(methods)
    def average(role,stage):
        seq = [v[role] for v in orders]
        rows = [a['all'] if stage is None else a['stages'][stage]['total'] for a in seq]
        return {k:float(np.mean([r[k] for r in rows])) for k in source.METRICS}
    total = {k:average(k,None) for k in orders[0]}
    def gain(k,stage=None,key='target'):
        return average('shared',stage)[key]-average(k,stage)[key]
    gates = dict(reuse=min(gain(k,0) for k in ('independent','cold'))>=1,
                 update=min(gain(k) for k in ('frozen','cold','legal','illegal'))>=2 and gain('frozen',key='legal')>=0,
                 camera=gain('plain')>=1,behavior=gain('simple')>0 and gain('ordinary',key='legal')>=-1
                 and gain('ordinary',1)>=0)
    return dict(total=total,opening={k:average(k,0) for k in orders[0]},orders=orders,gates=gates)


def report():
    sys.setrecursionlimit(max(5000,sys.getrecursionlimit()))
    from scripts.experimental import tt1730_approach_history as opt
    start = process_time()
    d,_,files = source.load()
    meta = source.ROOT/'results.json'
    original = _read(meta)
    assert all(digest(k)==v for k,v in original['pins'].items())
    p = source.job.p.base
    files.update([Path(__file__),Path(source.__file__),Path(opt.__file__),p.DATA,meta,ROOT/'PROTOCOL.md'])
    with np.load(p.DATA) as f:
        x = design(np.stack([opt.flight(z) for z in f['onset']]))
    panels = {k:panel(d['sides'],x,original['plans'],ids,original['panels'][k])
              for k,ids in [('later',np.arange(148,203)),('rapid',np.arange(61))]}
    gates = {k:all(v['gates'][k] for v in panels.values()) for k in panels['rapid']['gates']}
    return dict(panels=panels,gates=gates,cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['gates'],out['cpu'])
    for k,v in out['panels'].items():
        print(k,v['gates'])
        for role,row in v['total'].items():
            print(role,*[round(n,2) for n in row.values()],v['opening'][role]['target'])
