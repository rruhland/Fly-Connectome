"""CL190. Run the unmodified CL186 rankers on inverse wrist-contact options."""
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from . import free_roll as inverse
from .free_roll import study,old,base,digest,_read,_write
from .ranked_faces import trial,advance,stand,LEAD,drive,window,opening,learned,ROLES

ROOT = Path('artifacts/cl190_native_roll')


def eligible(data):
    return [int(i) for i,r in data['cases'].items() if r['group'] in ('hard','check') and r['rim']]


def run(core):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2190_speed_envelope as speed
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    start = process_time()
    d,b,_,_,files = trial.archives()
    src = inverse.ROOT/'results.json'
    plan = _read(src)
    prev = learned.ROOT/'results.json'
    for log in (plan,_read(prev)):
        assert all(digest(k)==v for k,v in log['pins'].items())
    mem,meta = learned.fit(*learned.load(files)[:4])
    assert meta==_read(prev)['training']
    cases = eligible(plan)
    assert len(cases)==6 and not set(d['launch'][cases])&set(meta['launches'])
    assert np.all(b['start_pad'][cases]==0)
    _,paths,limits,coef,_ = old.load(files)
    cuts = trial.cuts(d,files)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        arena,m,sim,stock = stand.setup(t)
    opening.geometry(arena.model,'stock')
    guard = ArmClearance(arena.model)
    np.testing.assert_array_equal(m.limits,limits)
    arm = speed.body.Arm()
    arm.coef[:3,0] += stand.DELTA
    np.testing.assert_array_equal(arm.coef,coef)
    bank = study.focus(arm,speed,*limits[1:,:5])
    tree = inverse.cKDTree(bank[1])
    def positions(p,bank,tree,arm,trace,limits):
        return np.vstack(list(inverse.faces(arm,bank,tree,limits,p)))
    teacher = SimpleNamespace(L=SimpleNamespace(S=speed,positions=positions))
    files.update([Path(__file__),ROOT/'PROTOCOL.md',src,prev,speed.body.MODEL])
    files.update(Path(o.__file__) for o in (inverse,study,old,base,learned,learned.model,opening,
                 trial,advance,window,stand,t.A,speed,speed.body,long,drive,base.simple,drive.T,drive.T.u))
    rows = []
    with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena),patch.object(advance,'LEAD',LEAD),
          patch.object(window,'LEAD',LEAD),patch.object(drive,'extended',advance.extended)):
        for i in cases:
            s = cuts[i]
            args = (np.zeros_like(m.actor.gain),s['q'],s['prev'],s['ref'],m.limits[0])
            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
            p = paths[i]
            path = p[(p[:,0]*60>=3)&(p[:,0]*60<=32)&(p[:,2]>=-1.82)]
            original = b['u'][i,:1]
            selected,counts = base.rank(teacher,arm,bank,tree,limits,arena,guard,path,b['at_cue'][i],
                                       int(b['lead'][i]),s['ref'],original[0,:LEAD],mem['all'])
            spec = plan['cases'][str(i)]
            assert counts[0]==spec['face'] and sum(counts[2:4])==spec['rim']
            n = len(selected[0]['id'])
            fields = dict(id=np.array([-1]),late=np.array([-1]),u=original,cost=np.array([np.nan]),
                          target=np.full((1,21),np.nan),rate=np.full((1,5),np.nan),estimated=np.array([np.nan]))
            z = {k:np.concatenate([v]+[r[k] for r in selected.values()]) for k,v in fields.items()}
            assert len(z['u'])==1+3*n and np.max(abs(z['u']))<=.800000001
            obs = drive.measure(t,arena,sim,c,bool(s['latch']),z['u'])
            np.testing.assert_array_equal(obs['approach'][0],b['approach'][i,0])
            assert obs['survived'][0,4]==b['outcome'][i,0,0]
            rows.append(dict(index=np.full(len(z['u']),i),role=np.r_[-1,np.repeat(np.arange(3),n)],
                             counts=np.tile(counts,(len(z['u']),1)),**z,**obs))
            print(i,counts,n,(obs['approach'][:,18]==1).sum(),obs['survived'][:,4].sum(),
                  obs['survived'].all(1).sum(),flush=True)
    dest = ROOT/'responses.npz'
    np.savez_compressed(dest,limits=limits,**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    arena.close()
    stock.close()


if __name__=='__main__':
    run(int(sys.argv[1]))
