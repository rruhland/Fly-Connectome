"""CL048. TT2280 development game sequence with the clamp rival as a reference."""
from contextlib import contextmanager, nullcontext
from itertools import chain
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from .stand import DELTA

ROOT = Path('artifacts/cl048_live_stand')
PLAN = ROOT/'PROTOCOL.md'
SOURCE = ROOT.parent/'tt2280_fresh_switch/online/protocol.json'
ROLES = ('clamp','stand','all')


def install(fx,arena,tree):
    """Same stand as CL026. Let the normal launch code set the gripped racket."""
    world = tree.find('worldbody')
    base = world.find("body[@name='learner_base']")
    p = np.fromstring(base.get('pos'),sep=' ')+DELTA
    assert p[1]+.07 < -arena.plant.table_half_length
    base.set('pos',fx._vector(p))
    arena.base_depth,arena.base_height = -p[1],p[2]
    stand = world.find("body[@name='tt20_table_end_clamp']")
    stand.clear()
    stand.set('name','tt20_table_end_clamp')
    half = (p[2]-.0024)/2
    fx._box(stand,'cl026_support',(0.,p[1],half),(.09,.07,half),(.3,.3,.3))
    return tree


def stationary(guard,arena):
    """Adapt TT1220's fast fixture replay to the stand's single fixed box."""
    import mujoco
    f = arena.partner.flight.model
    base = arena.model.body(guard.BODY)
    assert base.weldid[0]==0 and base.parentid[0]==0
    np.testing.assert_array_equal(base.pos,0.)
    np.testing.assert_array_equal(base.quat,[1.,0.,0.,0.])
    ids = np.flatnonzero(arena.model.geom_bodyid==base.id)
    assert [arena.model.geom(int(i)).name for i in ids]==['cl026_support']
    spec = mujoco.MjSpec()
    for key in ('timestep','gravity','iterations','integrator'):
        setattr(spec.option,key,getattr(f.opt,key))
    for i in range(f.ngeom):
        if f.geom(i).name!='ball':
            guard.copy_geom(spec.worldbody,f.geom(i))
    ball = spec.worldbody.add_body()
    ball.add_freejoint()
    guard.copy_geom(ball,f.geom('ball'),mass=guard.plant.BALL_MASS)
    src = arena.model.geom('cl026_support')
    guard.copy_geom(spec.worldbody,src)
    model = spec.compile()
    assert (model.nq,model.nv,model.nbody)==(7,6,2)
    clone = model.geom('cl026_support')
    for key in ('pos','size','quat','friction','contype','conaffinity'):
        np.testing.assert_allclose(getattr(clone,key),getattr(src,key))
    return model,{clone.id}


@contextmanager
def arena_context():
    from scripts.experimental import tt20_fixture as fx,tt37_opponent as live
    from scripts.experimental import tt256_reachable_opponent as ref,tt1220_clamp_guard as guard
    old = fx.TT20Arena._model_document
    def document(a):
        return install(fx,a,old(a))
    # TT37 is a general live arena. TT2260 installs the actual rival at course entry.
    # TT256's ReachableArena remains restricted to its own certified fixture.
    with (patch.object(fx.TT20Arena,'_model_document',document),
          patch.object(ref,'arena',live.arena),
          patch.object(guard,'stationary_model',lambda a:stationary(guard,a))):
        yield


def describe(a):
    cams = {}
    for i in range(a.model.ncam):
        c = a.model.camera(i)
        cams[c.name] = dict(parent=a.model.body(int(c.bodyid[0])).name,
                            pos=a.data.cam_xpos[i].tolist(),axis=a.data.cam_xmat[i].tolist())
    def xyz(name):
        return a.data.body(name).xpos.tolist()
    return dict(base=xyz('learner_base'),pivot=xyz('learner_shoulder'),
                paddle=a.data.geom('learner_racket').xpos.tolist(),
                streams=list(a.streams),cameras=cams,support=[a.model.geom(int(i)).name for i in
                np.flatnonzero(a.model.geom_bodyid==a.model.body('tt20_table_end_clamp').id)])


def run(role,n):
    assert role in ROLES and n in (4,12)
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2280_fresh_switch as task
    from scripts.experimental.tt4_transfer_trial import _read,_write,_hash
    F = task.F
    G = F.L.G.L.H.G
    folder = ROOT/role/'direct'
    folder.mkdir(exist_ok=True,parents=True)
    plan = folder/'protocol.json'
    p = _read(SOURCE)
    pins = [PLAN,SOURCE,Path(__file__).relative_to(Path.cwd()),Path('scripts/continual/stand.py')]
    p['pins'].update({str(k):_hash(k) for k in pins})
    p.update(mode='direct',fixture_role=role,reach_verified_for_stand=False,
             method=str(PLAN),gate='Diagnostic only. See CL048 protocol.')
    if plan.exists():
        assert _read(plan)==p
    else:
        _write(plan,p)

    class Every(F.L.Select):
        def step(self,j,x,q,prev,ref,limits):
            if not j:
                if self.m.recheck is None:
                    self.m.has_return = True
                else:
                    it = self.m.prior_returns
                    next(it)
                    self.m.prior_returns = chain([True],it)
            return super().step(j,x,q,prev,ref,limits)

    worker = G.S.C.worker
    def setup(cores):
        worker(cores)
        a = G.S.M.WORLD[0][0]
        meta = describe(a)
        assert ('cl026_support' in meta['support'])==(role!='clamp')
        _write(folder/'geometry.json',meta)

    with (task.J.study(ROOT/role),patch.object(G.S.C,'worker',setup),
          patch.object(F.L.G.L,'N',n),
          patch.object(F.L,'Select',Every) if role=='all' else nullcontext(),
          arena_context() if role!='clamp' else nullcontext()):
        F.play('direct',ROLES.index(role))


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
