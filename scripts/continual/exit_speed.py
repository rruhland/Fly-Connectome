"""CL105. Test the same strikes with the earlier face-speed residual."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import advance as trial
from .advance import a,cap,T,LEAD,_read,_write,digest

ROOT = Path('artifacts/cl105_exit_speed')
PLAN = ROOT/'PROTOCOL.md'
EXTRA = .20


def commands(ref,limits,arm,targets,extra):
    changed = targets.copy()
    changed[:,19] += extra
    return a.commands(dict(ref=ref),limits,arm,changed)


def run(panel,slot,core):
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    meta = trial.ROOT/f'trial-{panel}-{slot}.json'
    files = {PLAN,Path(__file__),body.MODEL,meta,trial.ROOT/'results.json'}
    files.update(Path(o.__file__) for o in (cap,trial,a,a.early.b.stand,body,T,s.A,long,s.C))
    assert all(digest(k)==h for k,h in _read(meta)['pins'].items())
    with np.load(meta.with_suffix('.npz')) as f:
        data = dict(f)
    setup = s.L.setup
    with cap.scene(panel,slot),patch.object(s.L,'setup',lambda _:setup(core)):
        arena,m,sim,stock = a.early.b.stand.setup(s)
    twist = cap.angle(panel,slot)
    for model in (arena.model,sim.model):
        cap.old.fixed.base.old.base.check(model,twist/.06)
    arm = body.Arm()
    a.adapt(arm,twist)
    records = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(arena),patch.object(a,'extended',trial.extended):
        for d,n,p,w,amount in cap.records(panel,slot,files):
            key = d['index'][n,:5]
            take = np.flatnonzero((data['index']==key).all(1)&(data['role']==1)&(data['depth']<1.10))
            if not len(take):
                continue
            orig, = np.flatnonzero((data['index']==key).all(1)&(data['role']==0))
            c = long.P.cache._Cut(d['state'][n],bool(d['received'][n]),long.D.args(w,m,-LEAD))
            latch = bool(d['latch'][n])
            prefix = np.array(p['actions'][w['t']-LEAD:w['t']])[:,:5]
            targets = data['target'][take]
            ref = w['ticks'][0]['ref']
            rates,ordinary = commands(ref,m.limits,arm,targets,0.)
            np.testing.assert_array_equal(rates,data['rate'][take])
            corrected,after = commands(ref,m.limits,arm,targets,EXTRA)
            changed = (abs(ordinary-after)>1.e-10).any(axis=(1,2))
            assert np.max(abs(after))<=.8
            # Recheck one matched earlier action per arrival while sharing all saved controls.
            batch = np.vstack((ordinary[:1],after))
            full = np.concatenate((np.broadcast_to(prefix,(len(batch),LEAD,5)),batch),axis=1)
            out = a.measure(s,arena,sim,c,latch,full)
            for name,v in out.items():
                np.testing.assert_allclose(v[0],data[name][take[0]],rtol=0.,atol=1.e-10)
            records.append(dict(index=data['index'][take],local=take,rate=corrected,changed=changed,
                                **{k:v[1:] for k,v in out.items()}))
            print(key,len(take),round(process_time()-start,2),flush=True)
    dest = ROOT/f'trial-{panel}-{slot}.npz'
    np.savez_compressed(dest,**{k:np.concatenate([r[k] for r in records]) for k in records[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    arena.close()
    stock.close()


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice,tt1432_long_cut
    cap.batch(run,ROOT,'trial')
