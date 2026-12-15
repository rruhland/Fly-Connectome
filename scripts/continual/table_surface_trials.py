"""CL259. Physical surface intervention. No optical feedback from changed shots."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import table_surface as rebound,midflight_trials as old
from .midflight_trials import _read,_write,digest,trial,capture,cap
from .table_surface import motor

ROOT = Path('artifacts/cl259_rebound')
LEVELS = {'regular':24.,'lively':12.,'muted':65.}


@contextmanager
def surface(arena,sim,value):
    assert arena.table_panels==('table',)
    objects = [m.geom('table') for m in (arena.model,sim.model)]
    for g in objects:
        np.testing.assert_array_equal(g.solref,[-100000.,-24.])
    try:
        for g in objects:
            g.solref[1] = -value
        yield
    finally:
        for g in objects:
            g.solref[1] = -24.


def calibrate(arena,r):
    flight = r.BallFlight(arena)
    m,d = flight.model,flight.data
    assert m.geom('table').solref[1]==arena.model.geom('table').solref[1]
    d.qpos[:3] = (0.,.5,r.TABLE_TOP+.0001)
    d.qvel[:3] = (0.,3.,-3.)
    touched = False
    for _ in range(35):
        r.mujoco.mj_step(m,d)
        if touched and not d.ncon:
            return float(d.qvel[2]/3.)
        touched |= bool(d.ncon)
    raise RuntimeError('No release in calibration')


def grade(t,long,arena,sim,body,s,lead,u):
    traces = []
    native = sim.trajectories
    def observe(*args,**kwargs):
        traces.append(kwargs['traces'])
        return native(*args,**kwargs)
    assert not s['received'] and not s['latch']
    with patch.object(sim,'trajectories',observe):
        y,a,_ = trial.grade(t,long,arena,sim,body,s,lead,u)
    assert len(traces)==3
    # TT2160 reuses trace slot zero for the final pre-impact state.
    track = traces[0][0,:,:6].copy()
    track[0] = np.nan
    # First rising frame after table contact and one more frame for clearance.
    ids = np.flatnonzero((track[:-1,5]<0)&(track[1:,5]>0))
    assert len(ids)>0
    j = int(ids[0])+2
    assert np.all(np.isfinite(track[j])) and track[j,4]<0
    assert not a[0,18] or j<60*a[0,0]
    return y,a,j,track[:j+1].copy()


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt29_rally_physics as r
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (old,rebound,motor,motor.prior,motor.cam,motor.path,capture,
        cap,trial,trial.stand,t,t.A,long,trial.advance,trial.advance.a,r))
    cases = old.cuts(files)
    setup = t.L.setup
    core = sorted(os.sched_getaffinity(0))[panel]
    with patch.object(t.L,'setup',lambda _:setup(core)):
        arena,body,sim,stock = trial.stand.setup(t)
    cal = {}
    for mode,value in LEVELS.items():
        with surface(arena,sim,value):
            cal[mode] = calibrate(arena,r)
    assert cal['muted']<cal['regular']<cal['lively']
    player = motor.Motor(False)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
        for idx,(group,path,g) in enumerate(capture.games(files)):
            if group!=panel:
                continue
            for j,p in enumerate(g['points']):
                for k,w in enumerate(p['windows'][1:],1):
                    s = cases[idx,j,k]
                    tick,h = cap.index(p,k)
                    lead = w['t']-tick
                    rec = dict(launch=p['card']['id'],leg=k,lead=lead)
                    for mode,value in LEVELS.items():
                        change = cal[mode]-cal['regular']
                        choices = [rebound.action(player,h,change*sign) for sign in ((0,1,-1) if change else (0,))]
                        u = np.stack([a[0][:lead+32] for a in choices])
                        active = min(len(u[0]),lead+len(w['ticks']))
                        np.testing.assert_array_equal(u[0,:active],np.array(p['actions'][tick:tick+active])[:,:5])
                        with surface(arena,sim,value):
                            y,a,b,track = grade(t,long,arena,sim,body,s,lead,u)
                        if not change:
                            assert y[0,0]==p['credit'][k]['legal']
                            ref = track
                            rec['sensitivity'] = choices[0][3].tolist()
                        # The first upward frame can be shifted by the collision.
                        # Match at the same tick, requiring at least one rising packet.
                        common = min(len(ref),len(track))-1
                        assert ref[common,5]>0 and track[common,5]>0
                        np.testing.assert_allclose(track[1:common-2],ref[1:common-2],atol=1.e-10,rtol=0.)
                        rec[mode] = dict(hit=(a[:,18]==1).tolist(),award=y.tolist(),ids=[c[1] for c in choices],
                            frame=common,delta=(track[common]-ref[common]).tolist(),state=track[common].tolist())
                    rows.append(rec)
            print(panel,idx,len(rows),round(process_time()-start,1),flush=True)
    arena.close()
    stock.close()
    assert len(rows)==[55,30][panel]
    _write(ROOT/f'panel-{panel}.json',dict(rows=rows,levels=LEVELS,calibration=cal,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
