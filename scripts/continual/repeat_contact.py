"""CL201. Native repeat observations. Truth confined to this offline diagnostic."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import impact_contrast as impact,encoder_trials as trial
from .encoder_trials import stand,advance,LEAD,digest,_write,_read

ROOT = Path('artifacts/cl201_repeat_contact')
DATA = ROOT/'repeats.npz'


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    d,b,m,files = impact.load()
    files.update([Path(__file__),ROOT/'PROTOCOL.md',Path('scripts/experimental/tt29_rally_rollout.cpp')])
    files.update(Path(o.__file__) for o in (long,t,t.A,advance,advance.a,trial,stand))
    memory = trial.cuts(d,files)
    setup = t.L.setup
    core = min(os.sched_getaffinity(0))
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,body,sim,stock = stand.setup(t)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i in np.where(d['panel']==1)[0]:
            opt, = np.where(m['outcome'][i,:,0])
            if not len(opt):
                continue
            s = memory[i]
            args = (np.zeros_like(body.actor.gain),s['q'],s['prev'],s['ref'],body.limits[0])
            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
            pad = b['start_pad'][i]
            u = m['u'][i,opt,pad:]
            repeats = []
            with patch.object(advance,'LEAD',LEAD-pad):
                for dz in (0.,-.001,.001):
                    cut = t.A.shifted(a,c,dz) if dz else c
                    out,pre = advance.extended(a,sim,cut,bool(s['latch']),u)
                    repeats.append(dict(pre=pre,approach=out['approach'],exit=out['exit'],outcome=out['legal']))
            row = {k:np.stack([r[k] for r in repeats],1) for k in repeats[0]}
            for key,v in row.items():
                np.testing.assert_array_equal(v if key=='outcome' else v[:,0],m[key][i,opt])
            rows.append(dict(index=np.full(len(opt),i),action=opt,**row))
    a.close()
    stock.close()
    np.savez_compressed(DATA,**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    files.add(DATA)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
