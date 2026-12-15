"""CL191. Separate teacher extraction, matched public action tapes and native grading."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import native_roll as prior,stroke_reuse as skill
from .native_roll import trial,advance,stand,LEAD,drive,opening,digest,_read,_write

ROOT = Path('artifacts/cl191_stroke_reuse')
ACTIONS = ('pan','wide','inside','fixed_wide','fixed_inside','stock')


def load(files,b):
    meta = prior.ROOT/'checks.json'
    dest = prior.ROOT/'responses.npz'
    files.update([meta,dest])
    assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
    with np.load(dest) as f:
        z = dict(f)
    examples,checks = [],[]
    for i in [13,15]:
        j = np.flatnonzero((z['index']==i)&(z['role']==1)&z['survived'].all(1))[0]
        assert not z['late'][j]
        examples.append((b['estimate'][i],z['target'][j,7:12],z['rate'][j],60*z['target'][j,0]))
        checks.append(z['u'][j])
    return examples,checks,np.unique(z['index'])


def select(d,b,exclude):
    use = [abs(skill.width(f))>=.16 and f[1]>=1.18 for f in b['estimate']]
    ix = np.flatnonzero(use&~np.isin(d['launch'],d['launch'][exclude]))
    assert np.bincount(d['panel'][ix]).tolist()==[22,10]
    assert len(set(d['launch'][ix]))==len(ix) and (b['start_pad'][ix]==0).all()
    return ix


def tapes(b,i,limits,examples):
    u = np.repeat(b['u'][i,:1],len(ACTIONS),axis=0)
    lead = int(b['lead'][i])
    for j in range(len(ACTIONS)-1):
        u[j,LEAD-lead:] = skill.commands(j,b['estimate'][i],b['at_cue'][i,5:],limits,lead,examples)
    assert abs(u).max()<=.80000001
    return u


def run(core):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    d,b,_,_,files = trial.archives()
    examples,checks,exclude = load(files,b)
    ix = select(d,b,exclude)
    cuts = trial.cuts(d,files)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        arena,m,sim,stock = stand.setup(t)
    opening.geometry(arena.model,'stock')
    files.update([Path(__file__),ROOT/'PROTOCOL.md'])
    files.update(Path(o.__file__) for o in (skill,skill.pan_drive,prior,trial,opening,advance,stand,t.A,long,drive))
    rows = []
    with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena),patch.object(advance,'LEAD',LEAD),
          patch.object(drive,'extended',advance.extended)):
        for j,i in enumerate(np.r_[13,15,ix]):
            s = cuts[i]
            args = (np.zeros_like(m.actor.gain),s['q'],s['prev'],s['ref'],m.limits[0])
            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
            u = tapes(b,i,m.limits,examples)
            if j<2:
                np.testing.assert_allclose(u[j+1],checks[j],atol=1.e-12,rtol=0.)
            obs = drive.measure(t,arena,sim,c,bool(s['latch']),u)
            np.testing.assert_array_equal(obs['approach'][-1],b['approach'][i,0])
            assert obs['survived'][-1,4]==b['outcome'][i,0,0]
            if j<2:
                assert obs['survived'][j+1].all()
            rows.append(dict(index=i,u=u,**obs))
    dest = ROOT/'responses.npz'
    np.savez_compressed(dest,limits=m.limits,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    arena.close()
    stock.close()


if __name__=='__main__':
    run(int(sys.argv[1]))
