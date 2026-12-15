"""CL176. Matched native branches with a public-only encoder training channel."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import encoder_inverse as learner,pan_authority as old,flex_drive
from .encoder_inverse import ROOT,ROLES,N,SIZES
from .drive_trials import advance,cap,test,LEAD,stand,digest,_write,_read

DATA = ROOT/'observations.npz'


def selection(d,b,ix):
    keep = (d['panel']==0)&~np.isin(d['launch'],d['launch'][ix])&(abs(b['onset'][:,0])>.16)
    keep &= (d['clock'][:,1]>=16)&(d['clock'][:,1]<25)
    chosen = {}
    for i in np.flatnonzero(keep):
        chosen.setdefault(d['launch'][i],i)
    pick = list(chosen.values())[:12]
    assert len(pick)==12 and len(set(d['launch'][pick])&set(d['launch'][ix]))==0
    return np.array(pick)


def archives():
    d,b,_,files = old.prev.study.load(flex_drive)
    files.update([old.DATA,old.ROOT/'checks.json'])
    assert all(digest(f)==h for f,h in _read(old.ROOT/'checks.json')['pins'].items())
    with np.load(old.DATA) as f:
        ix = f['index']
    return d,b,ix,selection(d,b,ix),files


def cuts(d,files):
    catalog = {}
    for panel,src in enumerate((cap,test)):
        for slot in range(4):
            path = src.ROOT/f'cuts-{slot}.npz'
            files.update([path,path.with_suffix('.json')])
            with np.load(path) as f:
                for i,k in enumerate(f['i']):
                    catalog[panel,int(k)] = {name:f[name][i] for name in ('state','prev','q','ref','received','latch')}
    return [catalog[x] for x in zip(d['panel'],d['index'])]


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    d,b,ix,practice,files = archives()
    files.update([Path(__file__),ROOT/'PROTOCOL.md',Path('scripts/experimental/tt29_rally_rollout.cpp')])
    files.update(Path(o.__file__) for o in (long,t,advance,advance.a,old,learner,flex_drive.base,flex_drive.base.base,
                 old.prev,old.prev.study,cap,test,stand))
    memory = cuts(d,files)
    setup = t.L.setup
    core = min(os.sched_getaffinity(0))
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    stride = m.limits[0,1:4]
    native = sim.trajectories
    def trace(*args,**kwargs):
        results = native(*args,**kwargs)
        captured.append(kwargs['traces'][:,tick-1:tick+1,6:11].copy())
        return results
    model = learner.Fit()
    data,training,policies = [],[],[]
    with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),patch.object(sim,'trajectories',trace)):
        for j,i in enumerate(np.r_[practice,ix]):
            s = memory[i]
            args = (np.zeros_like(m.actor.gain),s['q'],s['prev'],s['ref'],m.limits[0])
            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
            pad = b['start_pad'][i]
            tick = LEAD-pad+round(d['clock'][i,1])
            assert LEAD-pad+6<=tick-N and tick<d['u'].shape[2]-pad
            u = d['u'][i,1,pad:]
            if j<len(practice):
                moves = learner.apply(u,tick,learner.probes())
            else:
                moves = learner.interventions(u,tick,stride,policies)
                moves[1] = d['u'][i,3,pad:]
            assert np.max(abs(moves))<=.80000001
            captured = []
            with patch.object(advance,'LEAD',LEAD-pad):
                out,pre = advance.extended(a,sim,c,bool(s['latch']),moves)
                assert len(captured)==1
                q = captured[0]
                np.testing.assert_array_equal(out['approach'][0],d['approach'][i,1])
                np.testing.assert_array_equal(out['exit'][0],d['exit'][i,1])
                commands = moves[:,tick-N:tick,1:4].copy()
                if j<len(practice):
                    used = model.observe(commands,q[:,:,1:4])
                    training.append(dict(commands=commands,q=q,used=used))
                    if j+1 in SIZES:
                        policies.append(learner.inverse(model.response()))
                    continue
                np.testing.assert_array_equal(out['approach'][1],d['approach'][i,3])
                labels = [out['legal']]
                for shift in (-.001,.001):
                    other = t.A.shifted(a,c,shift)
                    labels.append(advance.extended(a,sim,other,bool(s['latch']),moves)[0]['legal'])
                outcome = np.stack(labels,axis=1).astype(bool)
                np.testing.assert_array_equal(outcome[:2],d['outcome'][i,[1,3]])
                data.append(dict(q=q,commands=commands,pre=pre,outcome=outcome,
                              approach=out['approach'],exit=out['exit']))
    a.close()
    stock.close()
    def pack(rows,prefix):
        return {prefix+k:np.stack([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(DATA,index=ix,practice=practice,stride=stride,policies=policies,
                        **pack(training,'training_'),**pack(data,''))
    files.add(DATA)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
