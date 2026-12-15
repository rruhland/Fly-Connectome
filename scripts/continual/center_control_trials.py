"""CL205. Native forks with changes confined to commands after the public trigger."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import os
import numpy as np
from . import center_control as player,diverse_practice as history,center_capture as capture
from .repeat_contact import trial,stand,advance,LEAD,digest,_write,_read

ROOT = Path('artifacts/cl205_center_control')
DATA = ROOT/'trials.npz'
ROLES = ('original','cap','stock','varied')


def plans(limits):
    d,b,q,p,r,arm,shift,files = history.prior.samples()
    with np.load(capture.DATA) as record:
        assert (record['tick']==6).all()
        forecast = record['forecast']
    ids = np.flatnonzero(d['panel']==0)
    stock = history.practice(q,r,ids*0,ids)
    varied = history.practice(q,r,ids%9,ids)
    rows = []
    for i in np.flatnonzero(d['panel']==1):
        f = forecast[i]
        j = player.schedule(f)
        assert d['approach'][i,-1,0]*60-.125-LEAD+b['start_pad'][i]>j
        u = d['u'][i,-1]
        seq = [u]
        changes,obs = [],[]
        for model in (None,stock,varied):
            delta,measure = player.adjust(model,arm,shift,f,q[i,-1,j-1:j+1],r[i,-1,j-1:j+13])
            v = u.copy()
            v[LEAD:] = player.apply(u[LEAD:],j,r[i,-1],delta,limits)
            np.testing.assert_array_equal(v[:LEAD+j],u[:LEAD+j])
            assert abs(v).max()<=.800000001
            seq.append(v)
            changes.append(delta)
            obs.append(measure)
        rows.append(dict(index=i,group=d['group'][i],tick=j,u=np.stack(seq),
                         delta=np.stack(changes),observation=np.stack(obs)))
    return d,b,rows,files


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    setup = t.L.setup
    core = min(os.sched_getaffinity(0))
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    d,b,rows,files = plans(m.limits)
    files.update([Path(__file__),ROOT/'PROTOCOL.md',Path('scripts/experimental/tt29_rally_rollout.cpp')])
    files.update(Path(o.__file__) for o in (long,t,t.A,advance,advance.a,trial,stand,history,history.prior,player))
    memory = trial.cuts(d,files)
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for row in rows:
            i = row['index']
            s = memory[i]
            args = (np.zeros_like(m.actor.gain),s['q'],s['prev'],s['ref'],m.limits[0])
            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
            pad = b['start_pad'][i]
            with patch.object(advance,'LEAD',LEAD-pad):
                labels = []
                for dz in (0.,-.001,.001):
                    cut = t.A.shifted(a,c,dz) if dz else c
                    out,pre = advance.extended(a,sim,cut,bool(s['latch']),row['u'][:,pad:])
                    if not dz:
                        row.update(pre=pre,approach=out['approach'],exit=out['exit'])
                    labels.append(out['legal'])
            row['outcome'] = np.stack(labels,axis=1).astype(bool)
            for key in ('pre','approach','exit','outcome'):
                np.testing.assert_array_equal(row[key][0],d[key][i,-1])
    a.close()
    stock.close()
    np.savez_compressed(DATA,limits=m.limits,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(DATA)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
