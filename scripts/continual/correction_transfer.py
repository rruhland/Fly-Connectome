"""CL233. Disjoint replication and subsequent learning from single corrected strokes."""
from copy import deepcopy
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import path_correction as job,arrival_score as archive
from .path_correction import fit,motor,skill,advance,stand,cap,digest,_write,_read

ROOT = Path('artifacts/cl233_correction_transfer')
LIVE = ('online','reset','wins','faults','cold')
N = len(job.ROLES)*4


class Stream:
    def __init__(self,prior):
        self.prior = prior
        self.mem = {k:deepcopy(prior) for k in LIVE}
        self.mem['cold'] = skill.Response()
        self.last = None

    def issue(self,r,clock,delta,initial,limits,launch):
        if launch!=self.last:
            self.mem['reset'] = deepcopy(self.prior)
        self.last = launch
        x = skill.features(r,initial,clock,delta,limits,r['source'])['x']
        goals,plans,counts = [],[],[]
        self.pending = []
        for m in self.mem.values():
            error = m.predict(x) if m.n else np.zeros(5)
            goal = job.offsets(delta,error,delta,delta)[1]
            plans.append(motor.path.adapt(r,goal,clock,initial[5:],limits))
            counts.append(m.n)
            goals.append(goal)
            self.pending.append(skill.features(r,initial,clock,goal,limits,r['source']))
        return np.stack(plans),np.stack(goals),np.array(counts)

    def update(self,q,won,n):
        writes = []
        for (name,m),r,h,y in zip(self.mem.items(),self.pending,q,won,strict=True):
            old = m.n
            if r['tick']<=n and (name!='wins' or y) and (name!='faults' or not y):
                m.observe(r['x'],skill.interpolate(h,r['tick'])-r['target'])
            writes.append(m.n-old)
        self.pending = []
        return np.array(writes)


def prepare(files):
    paths,limits,prior,test,earlier,random = job.prepare(files)
    b,m,_,r,_,_ = archive.load(files)
    assert not set(b['launch'][103:])&(set(b['launch'][:103])|set(test['launch']))
    assert len(set(b['launch'][103:]))==27
    return paths,limits,prior,earlier,random,b,m,r


def actions(stream,setup,i):
    paths,limits,prior,earlier,random,b,m,r = setup
    j = i-103
    x,z,t,vx,vy,vz = r['frozen'][j]
    initial = b['at_cue'][i]
    obs = np.array([x,motor.path.PLANE,z]),np.array([vx,vy,vz]),t
    u,meta = motor.path.predict(paths,obs,initial,limits,'learned')
    proposed,change = job.programs(prior,paths,limits,initial,meta,earlier[j],random[j])
    np.testing.assert_array_equal(proposed[0],u)
    idx,clock,*d = meta[0]
    live,goals,counts = stream.issue(paths[int(idx)],clock,np.array(d),initial,limits,b['launch'][i])
    begin = 14-b['lead'][i]
    commands = np.concatenate((proposed.reshape(N,46,5),live))
    commands = np.concatenate((np.tile(m['u'][i,0,:begin],(len(commands),1,1)),commands[:,:46-begin]),axis=1)
    np.testing.assert_array_equal(commands[:4],r['u'][j,5:9])
    assert abs(commands).max()<=.800000001
    return dict(index=i,goals=goals,counts=counts,meta=meta,change=change,u=commands)


def run(slot,core):
    if slot>1:
        return
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(o.__file__) for o in (job,fit,skill,job.job,archive,archive.prior,archive.job,
             motor,motor.path,stand,cap.cap,long,t,t.A,advance,advance.a,job.job.trial))
    setup = prepare(files)
    _,_,prior,_,_,b,m,r = setup
    d,_,_,pins = fit.old.load()
    files.update(pins)
    states = job.job.trial.cuts(d,files)
    factory = t.L.setup
    with patch.object(t.L,'setup',lambda _:factory(core)):
        a,body,sim,stock = stand.setup(t)
    rows = []
    stream = Stream(prior)
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i in np.flatnonzero((b['group']==slot)&(np.arange(155)>=103)):
            row = actions(stream,setup,i)
            pad = b['start_pad'][i]
            s = states[i]
            lead = 14-pad
            u = row['u'][:,pad:]
            q,out = job.job.execute(a,sim,long,body,s,lead,u,lead-b['lead'][i])
            y = np.zeros((len(u),3),bool)
            y[:,0] = out['legal']
            np.testing.assert_array_equal(out['approach'][:4],r['approach'][i-103,5:9])
            row.update(q=q[N:],writes=stream.update(q[N:],y[N:,0],32+b['lead'][i]))
            args = (np.zeros_like(body.actor.gain),s['q'],s['prev'],s['ref'],body.limits[0])
            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
            ids = np.flatnonzero(y[:,0])
            if len(ids):
                with patch.object(advance,'LEAD',lead):
                    for k,dz in enumerate((-.001,.001),1):
                        cut = t.A.shifted(a,c,dz)
                        z,_ = advance.extended(a,sim,cut,bool(s['latch']),u[ids])
                        y[ids,k] = z['legal']
            np.testing.assert_array_equal(y[:4],r['outcome'][i-103,5:9])
            rows.append(dict(**row,outcome=y,hit=out['approach'][:,18]==1))
    a.close()
    stock.close()
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
