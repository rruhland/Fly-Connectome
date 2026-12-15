"""CL184. Diagnose scheduled arrival after the teacher missed. No new selection."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from .early_faces import ROOT,INDEX,trial,stand,advance,LEAD,_read,_write,digest


def load():
    meta = ROOT/'checks.json'
    m = _read(meta)
    assert all(digest(k)==v for k,v in m['pins'].items())
    with np.load(ROOT/'responses.npz') as f:
        return dict(f),m


def run(core):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    data,_ = load()
    d,b,_,_,files = trial.archives()
    memory = trial.cuts(d,files)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        arena,m,sim,stock = stand.setup(t)
    native = sim.trajectories
    def record(*args,**kwargs):
        result = native(*args,**kwargs)
        captured.append(kwargs['traces'][:,:LEAD+33,:16].copy())
        return result
    captured = []
    with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena),
          patch.object(advance,'LEAD',LEAD),patch.object(sim,'trajectories',record)):
        for i in INDEX:
            s = memory[i]
            args = (np.zeros_like(m.actor.gain),s['q'],s['prev'],s['ref'],m.limits[0])
            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
            match = data['index']==i
            out,_ = advance.extended(arena,sim,c,bool(s['latch']),data['u'][match])
            np.testing.assert_array_equal(out['approach'],data['approach'][match])
            np.testing.assert_array_equal(out['legal'],data['survived'][match,4])
    arena.close()
    stock.close()
    trace = np.concatenate(captured)
    assert len(trace)==len(data['index'])
    path = ROOT/'tracking.npz'
    np.savez_compressed(path,trace=trace)
    files = [path,ROOT/'checks.json',Path(__file__)]
    _write(ROOT/'tracking.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
