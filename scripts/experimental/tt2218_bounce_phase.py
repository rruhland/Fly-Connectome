"""Isolate sensitivity to where a table impact falls within a physics step."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2217_bounce_precision as B
from .tt4_transfer_trial import _hash,_read,_write

H,W = B.H,B.W
ROOT = Path('artifacts/tt2218_bounce_phase')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'phase.npz'
MULT = [1,2,4,8]
PHASE = np.linspace(0,1,17)


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(B.__file__),B.PLAN,B.DATA,B.ROOT/'record.json',Path(H.native.__file__)]
    _write(PLAN,dict(pins={**_read(B.PLAN)['pins'],**W.T.G.B.A.pins(files)},mult=MULT,phase=PHASE.tolist(),
        method='Diagnostic only. Same 61 onset trajectories in an isolated '
        'no-arm solver. Before a full flight, advance the incoming state '
        'through a fraction of one free-flight step using semi-implicit '
        'velocity and position and world spin decay. Compare heights at the '
        'same y-plane. A whole step should rejoin the initial trajectory. '
        'Repeat at 2x, 4x and 8x integration frequency with the same contact '
        'settings. Check 1 mm perturbations at every rate against that '
        'rate’s own unperturbed trajectory. Score no games at altered rates. '
        'Measure nominal changes across rates as well as sensitivity.',
        gate='Flag discrete timing if median phase spread exceeds 5 mm at '
        '480 Hz and drops by at least 75% at 3840 Hz.'))


def advance(s,dt,flight):
    x,v,w = s.reshape(3,3)
    a = -flight.drag*np.linalg.norm(v)*v+flight.lift*np.cross(w,v)-[0.,0.,9.81]
    v = v+dt*a
    return np.r_[x+v*dt,v,(1.-dt*H.native.SPIN_DECAY)*w]


def run():
    design()
    a,_,_ = H.L.setup(0)
    flight = H.native.NativeBallFlight(a)
    dt = flight.dt
    assert abs(480*dt-1.)<1.e-12
    with np.load(B.DATA) as f:
        states = f['s']
    rows = []
    for mult in MULT:
        flight.model.opt.timestep = flight.dt = dt/mult
        tests = []
        for s in states:
            shifted = [advance(s,alpha*flight.dt,flight) for alpha in PHASE]
            shifted.extend([s+sign*np.eye(9)[2]*.001 for sign in (-1,1)])
            tests.append([B.predict(flight,u) for u in shifted])
        rows.append(tests)
        print(mult,flush=True)
    rates = dict(ball=flight.model.geom('ball').solref.tolist(),
                 table=flight.model.geom(next(iter(flight.surface))).solref.tolist())
    np.savez_compressed(DATA,v=np.array(rows))
    _write(ROOT/'record.json',dict(plan=_hash(PLAN),data=_hash(DATA),solref=rates))


if __name__=='__main__':
    run()
