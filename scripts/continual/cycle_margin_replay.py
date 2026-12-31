"""CL2027. Mechanical witness reissue. No policy, authorization or control route."""
from functools import lru_cache
from time import process_time
import numpy as np

from .cycle_margin_screen import load, save, model
from . import field_court as c, field_rates_score as audit

REPEATS = 8
JITTER = .30


@lru_cache(maxsize=1)
def access():
    """All positions and arrival rates reached in 18 bounded increments from zero."""
    states = {(0,0):()}
    for _ in range(18):
        after = {}
        for (pos,speed),path in states.items():
            for v in range(max(-8,speed-4),min(8,speed+4)+1):
                if abs(pos+v)<=34:
                    after.setdefault((pos+v,v),path+(pos+v,))
        states = after
    return states


def commands(rates,offset=0):
    cycle = model.command(rates)+np.array([0,0,offset])
    n = len(cycle)
    # Choose a common phase for all signs. The control is only an offline input.
    prefix = np.column_stack([access()[(x,v)] for x,v in zip(cycle[-1],rates[-1],strict=True)])
    tape = np.vstack([prefix,np.tile(cycle,((180+n-1)//n+REPEATS+1,1))])
    d = np.diff(tape,axis=0,prepend=0)
    assert abs(tape).max()<=34 and abs(d).max()<=8 and abs(np.diff(d,axis=0,prepend=0)).max()<=4
    return np.pad(tape,((0,0),(1,1)))


def intervals(n,phase):
    t = (np.arange(n)[:,None]+model.earlier.END).ravel()
    offsets = (t-t[phase]+n/2)%n-n/2
    return offsets,abs(offsets)<=JITTER+1.e-8


def upper(record):
    """The weakest independent per-phase maximum also bounds a common solution."""
    t = model.earlier.END
    near = abs((t[:,None]-t+.5)%1.-.5)<=JITTER+1.e-8
    cap = np.where(near,np.array(record["point_by_phase"])[None,:],np.inf).min(axis=1)
    return float(np.minimum(cap,record["upper_by_phase"]).max())


def gap(paddle,phase,n):
    """Ideal vertical equal-height flight minus moving center. Units metres."""
    ids = np.arange(phase,phase+22*n+1)
    t = (np.arange(n+1)[:,None]+model.earlier.END).ravel()[ids]
    t = (t-t[0])/30.
    ball = 4.905*t*(n/30.-t)
    clearance = ball-(paddle[ids]-paddle[ids[0]])
    early = np.flatnonzero(clearance[1:-1]<=0.)
    stop = int(early[0])+1 if len(early) else len(clearance)-1
    return [1000.*clearance[:stop+1].max(),1000.*clearance[-1],bool(len(early))]


def linear(matrix,n,rates,phase):
    speed = model.motions(matrix,rates[None])[0]
    _,mask = intervals(n,phase)
    delta = speed*np.tile(model.earlier.DURATION,n)
    assert abs(delta.sum())<1.e-10
    paddle = np.cumsum(np.tile(delta,2))
    return dict(lift=speed[phase],floor=speed[mask].min(),gap=gap(paddle,phase,n),
                amplitude_mm=1000.*np.ptp(paddle))


def motion(ramp,n):
    # Cyclic wrap is present in the eight repeated cycles. Latest positions at 30 Hz.
    length = REPEATS*n
    return audit.motion(ramp[:,-length-1:])[0]


def reissue(p,n,all_rates,phases):
    steps = n*22
    tapes = np.repeat(np.stack([commands(r) for r in all_rates]),3,axis=0)
    configs = np.repeat(p[None],len(tapes),axis=0)
    configs[:,106] = np.tile([-1.,0.,1.],len(all_rates))
    world = c.Court(configs)
    k = (REPEATS+1)*n
    before = world.advance(tapes[:,:-k])
    recent = world.advance(tapes[:,-k:],dense=True)
    tail = world.advance(np.repeat(tapes[:,-1:],15,axis=1))
    data = np.concatenate([before[:,-1:],recent.reshape(len(tapes),-1,26)],axis=1)
    dz = np.diff(data[:,:,c.FACE],axis=1)
    dt = np.diff(data[:,:,c.TIME],axis=1)
    normal = data[:,1:,c.NORMAL]
    lift = np.sum(dz*normal,axis=-1)/dt
    tilt = np.rad2deg(np.arccos(normal[:,:,2].clip(-1.,1.)))
    positions = data[:,1:,8]
    after = np.concatenate([data[:,-1:,c.FACE],tail[:,:,c.FACE]],axis=1)
    travel = 1000.*np.linalg.norm(np.diff(after,axis=1),axis=2).sum(axis=1)
    output = []
    for i,phase in enumerate(np.repeat(phases,3)):
        _,mask = intervals(n,phase)
        # Do not wrap the jitter samples across unrelated repeated cycles.
        delta = np.flatnonzero(mask)
        relative = (delta-phase+steps//2)%steps-steps//2
        start = np.arange(REPEATS)*steps+phase
        # For a phase near the beginning, use the next eight complete windows.
        windows = (start[:,None]+relative[None])
        if windows.min()<0:
            windows += steps
        assert windows.max()<lift.shape[1]
        loc = windows[:,relative==0].ravel()
        observed = lift[i,loc]
        arcs = [gap(positions[i,j*steps:],phase,n) for j in range(REPEATS)]
        sample = dict(sign=int(configs[i,106]),minimum=observed.min(),maximum=observed.max(),
                      jitter=lift[i,windows].min(),tilt=tilt[i,loc].max(),gaps=arcs,
                      path_mm=travel[i],issued=motion(tapes[i:i+1],n),
                      measured=motion(recent[i:i+1,:,-1,c.Q],n))
        output.append(sample)
    return [output[i:i+3] for i in range(0,len(output),3)]


def evaluate(p,record):
    n = record["period"]
    rates = np.array([record["rates"],record["window_rates"]])
    phases = (record["phase"],record["window_phase"])
    matrix = model.mapping(p,n)
    native = reissue(p,n,rates,phases)
    observations = []
    for r,phase,actual in zip(rates,phases,native,strict=True):
        observed = linear(matrix,n,r,phase)
        observations.append(dict(observed,native=actual,phase=phase,range=np.ptp(model.command(r),axis=0)))
    np.testing.assert_allclose([observations[0]["lift"],observations[1]["floor"]],
                               [record["point"],record["robust_lo"]],atol=1.e-12)
    cap = upper(record)
    assert cap>=record["robust_lo"]-1.e-10 and cap<=record["point"]+1.e-10
    return dict(period=n,upper=cap,point=observations[0],window=observations[1])


def unique(kind):
    records = load(kind+".json.gz")["rows"]
    for i,g in enumerate(records):
        j = model.BODIES.index(g["body"])
        if j>=2:
            assert g["results"]==records[i-j+1]["results"]
            continue
        yield g,model.setup(g["tool"],j,kind)


def main():
    for kind in model.VARIANTS:
        name = f"replay-{kind}.json.gz"
        if (model.ROOT/name).exists():
            continue
        t0 = process_time()
        rows = []
        for group,p in unique(kind):
            rows.append(dict(group,results=[evaluate(p,r) for r in group["results"]]))
        print(kind,len(rows),round(process_time()-t0,1),flush=True)
        save(name,dict(rows=rows,cpu=process_time()-t0))


if __name__=="__main__":
    main()
