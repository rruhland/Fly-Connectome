"""CL127. Estimate action access with a changed handle and recomputed inertia."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import preview as job
from .preview import cap,b,prior,LEAD,_read,_write,digest

ROOT = Path('artifacts/cl127_leverage')
PLAN = ROOT/'PROTOCOL.md'
EXTRA = .040


def extend(tree,extra):
    handle = tree.find(".//geom[@name='learner_handle']")
    line = np.fromstring(handle.get('fromto'),sep=' ')
    np.testing.assert_allclose(line,[0.,0.,.022,0.,0.,-.043])
    line[-1] -= extra
    handle.set('fromto',' '.join(map(str,line)))


def setup(s,body,extra,stock_setup):
    build = body._paddle
    def paddle(tree,grasp):
        build(tree,grasp)
        if extra:
            extend(tree,extra)
    with patch.object(s.L,'setup',lambda _:stock_setup),patch.multiple(body,_BLADE_DEPTH=.092+extra,_paddle=paddle):
        arena,m,sim,stock = b.stand.setup(s)
    for model in (arena.model,sim.model):
        blade = model.geom('learner_racket')
        handle = model.geom('learner_handle')
        bat = model.body('learner_paddle')
        np.testing.assert_allclose(blade.pos,[0.,0.,-.092-extra])
        np.testing.assert_allclose(handle.size[:2],[.0085,(.065+extra)/2])
        np.testing.assert_allclose(bat.mass,.115)
        assert abs(handle.pos[2]-handle.size[1]-blade.pos[2])<blade.size[0]
    return arena,m,sim,stock,np.r_[bat.ipos,bat.inertia,model.eq_data[model.equality('tt19_grasp').id]]


def options(g,arm,bank,tree,limits,arena,guard,path,q,anchor,lead):
    l = g.L
    try:
        hits = l.positions(path,bank,tree,arm,np.r_[np.zeros(6),q][None],limits)
    except ValueError as exc:
        if 'need at least one array to concatenate' not in str(exc):
            raise
        hits = np.empty((0,19))
    hits = hits[(hits[:,0]*60>=3)&(hits[:,0]*60<=32)]
    useful = prior.a.early.practice.old.candidates(hits,hits[:,7:12],limits,arm,l)
    pool = useful[prior.old.travel(useful,q,lead/60,l.S.SPEED)]
    checks = []
    def valid(r):
        check = prior.T.u.static(arena,guard,r[7:12],r[12:15],r[15:18])
        if check[0]<-.003:
            return False
        checks.append(check)
        return True
    labels = prior.a.early.window(60*(pool[:,0]-anchor))
    groups = [prior.a.early.choose(pool[labels==k],limits[1],valid) for k in range(3)]
    return np.vstack(groups),[len(hits),len(useful),len(pool),*map(len,groups)],checks


def run(slot,core):
    import mujoco
    from scripts.experimental import tt2310_rapid_practice as s,tt2362_face_access as g,tt1432_long_cut as long
    from scripts.experimental import tt19_so101 as body,tt29_arm_clearance as cad
    start = process_time()
    cut = job.ROOT/f'cuts-{slot}.json'
    src = job.ROOT/f'trial-{slot}.json'
    for f in (cut,src):
        assert all(digest(k)==v for k,v in _read(f)['pins'].items())
    l = g.L
    files = {PLAN,Path(__file__),cut,src,l.S.body.MODEL}
    files.update(Path(o.__file__) for o in (cap,job,prior,prior.old,prior.a,prior.a.early,prior.a.early.practice.old,
               prior.T,prior.T.u,b,b.stand,body,cad,g,l,l.S,l.S.body,long,s.D,s.A,s.C,l.B.H.native))
    with np.load(cut.with_suffix('.npz')) as f,np.load(src.with_suffix('.npz')) as h,np.load(b.DATA) as z:
        d,base,old = dict(f),dict(h),dict(z)
    np.testing.assert_array_equal(d['i'],base['index'])
    arrivals = list(cap.points(files))
    rows = []
    stock_setup = s.L.setup(core)
    for j,extra in enumerate((0.,EXTRA)):
        arena,m,sim,stock,params = setup(s,body,extra,stock_setup)
        guard = cad.ArmClearance(arena.model)
        assert arena.model.geom('cl026_support').id in sim.second
        flight = l.B.H.native.NativeBallFlight(arena)
        arm = l.S.body.Arm()
        arm.coef[:3,0] += b.stand.DELTA
        arm.coef[9,0] += extra
        bank = l.S.sample(arm,*m.limits[1:,:5])
        tree = l.cKDTree(bank[1])
        with (s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(arena),
              patch.object(prior.a,'extended',prior.old.extended),patch.object(prior.old,'LEAD',LEAD),
              patch.object(prior,'LEAD',LEAD)):
            for n,i in enumerate(d['i']):
                idx,k,p = arrivals[i]
                assert idx==i
                w = p['windows'][k]
                lead = int(base['lead'][n])
                q = w['pre'][-lead]['q'][:5]
                args = (np.zeros_like(m.actor.gain),d['q'][n],d['prev'][n],d['ref'][n],m.limits[0])
                c = long.P.cache._Cut(d['state'][n],bool(d['received'][n]),args)
                path = g.path(flight,dict(leg=k),p,w)
                c.restore(arena)
                mujoco.mj_forward(arena.model,arena.data)
                assert arena.data.eq_active[arena.model.equality('tt19_grasp').id]
                valid = not guard.violations(arena.data,update=False)
                opts,counts,checks = options(g,arm,bank,tree,m.limits,arena,guard,path,q,old['approach'][i,0,0],lead)
                u = base['u'][n,:1]
                if len(opts):
                    rates,_ = prior.a.commands(w['ticks'][0],m.limits,arm,opts)
                    moves = prior.movement(d['ref'][n],m.limits,u[0,:LEAD],opts,rates,lead)
                    u = np.concatenate([u,moves])
                obs = prior.a.measure(s,arena,sim,c,bool(d['latch'][n]),u)
                if not j:
                    np.testing.assert_array_equal(obs['survived'][0],base['survived'][n,0])
                size = len(u)
                rows.append(dict(index=np.full(size,i),tool=np.full(size,j),valid=np.full(size,valid),
                     original=np.arange(size)==0,counts=np.tile(counts,(size,1)),params=np.tile(params,(size,1)),
                     check=np.array([[0.,0.,0.]]+checks),target=np.vstack([np.zeros((1,21)),opts]),**obs))
                print(i,j,valid,counts,obs['survived'].all(1).sum(),flush=True)
        arena.close()
        del bank,tree
    stock_setup[0].close()
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
