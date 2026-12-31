"""CL2086. Recheck selected simulation diagnostics on motion and blade shifts."""
import argparse
import json
from time import process_time
import numpy as np
from scipy.ndimage import minimum_filter1d

from . import motion_margin86 as m
from .motion_margin86_run import threshold, save


def universal_floor(height, e):
    if not (0. < height and 0 <= e <= 1):
        raise ValueError("Expected positive rise and passive restitution")
    return float(np.sqrt(2*m.GRAVITY*height) * (1-e)/(1+e))


def alternate(trace,n):
    """Necessary speeds allowing height shifts and alternating flight intervals."""
    duration = 5*n
    assert len(trace) % duration == 0
    phases = np.arange(duration)
    offsets = np.arange(-9,10)
    cycles = np.arange(2*(len(trace)//duration))
    hits = phases[None,:,None]+duration*cycles+offsets[:,None,None]*(cycles%2)
    t = np.diff(hits,axis=-1,append=hits[:,:,:1]+len(cycles)*duration)/m.RATE
    slots = hits%len(trace)
    z = trace[:,3][slots]
    dy = np.roll(z,-1,axis=-1)-z
    depart = .5*m.GRAVITY*t+dy/t
    arrive = np.roll(.5*m.GRAVITY*t-dy/t,1,axis=-1)
    available = minimum_filter1d(trace[:,4],size=12,mode="wrap",origin=-1)[slots]
    tilt = minimum_filter1d(trace[:,5],size=12,mode="wrap",origin=-1)[slots]
    height = depart**2/(2*m.GRAVITY)
    ok = (height >= .045) & (arrive > 0.) & (depart > 0.) & (available > 0.) & (tilt >= np.cos(np.deg2rad(3.)))
    boundary = np.where(ok, (depart-available)/np.maximum(1.e-12,arrive+available), np.inf).max(2)
    if not np.isfinite(boundary).any():
        return None
    k,j = np.unravel_index(np.argmin(boundary), boundary.shape)
    return dict(needed=float(boundary[k,j]), offset_ms=float(offsets[k]*1000/m.RATE),
                fixed=float(boundary[9].min()) if np.isfinite(boundary[9]).any() else None,
                min_rise_mm=float(height[k,j].min()*1000.), max_dy_mm=float(np.max(abs(dy[k,j]))*1000.))


def tails(u, arm, n, limit, corrected):
    """Stop at every control phase, including stops that exceed normal braking."""
    period = u[0,-m.horizon(n,corrected):]
    ended, allowed = [], []
    for i in range(len(period)):
        selected = np.vstack([u[0],period[:i]])
        tail = np.tile(selected[-1], (15,1))
        allowed.append(bool((abs(selected[-1]-selected[-2]) <= m.LIMITS[limit][1]).all()))
        trace = m.replay(np.vstack([selected,tail])[None],arm,16)[0,19:,:4]
        path = abs(np.diff(trace,axis=0)).sum(0)
        extension = np.maximum(trace.max(0)-np.maximum(trace[0],trace[-1]),
                               np.minimum(trace[0],trace[-1])-trace.min(0))
        ended.append(np.r_[path[:3], path[3]*1000, extension[:3], extension[3]*1000])
    data = np.array(ended)
    return dict(count=len(ended), ordinary=sum(allowed), median=np.median(data,axis=0).tolist(),
                worst=data.max(0).tolist(), max_total=float(data[:,:3].sum(1).max()),
                max_ordinary=float(data[allowed,:3].sum(1).max()) if any(allowed) else None)


def stress(label, best, cut, corrected):
    limit, mode = label.split("_")
    n = best["n"]
    length = m.horizon(n,corrected)
    batch, design, amp = m.bank(n,limit,mode=="center")
    ix = best["id"]
    u = m.complete(batch[ix:ix+1],n,corrected)
    assert design[ix].tolist() == best["design"] and amp[ix].tolist() == best["amplitudes"]
    delta = np.diff(u[0],axis=0)
    velocity = np.diff(u[0,-length-1:],axis=0)
    pair = [m.analyze(m.replay(u,key,length),n,cut) for key in m.BODIES]
    ideal = [int(np.argmax(p["level"][0])) for p in pair]
    common = int(np.argmax(np.minimum(pair[0]["level"][0],pair[1]["level"][0])))
    variants = [(a, t, .0076) for a in m.BODIES for t in ("rigid","A","B","C","D")]
    variants += [("coupled","rigid",.01837)]
    variants += [(f"omit_{a}","rigid",.0076) for a in range(41,51)]
    outputs = {}
    for arm,tool,receipt in variants:
        name = arm+"_"+tool+("_late" if receipt>.01 else "")
        # Give even the slowest mode 7.5 s of unbroken repeated excitation.
        periodic = u[0,-length:]
        solver = np.concatenate([u,np.tile(periodic,(1, int(np.ceil(225/length)),1))],axis=1)
        state = m.replay(solver,arm,2*length,tool=tool,receipt=receipt)[0]
        previous, trace = np.split(state,2)
        scored = m.analyze(trace[None],n,cut)
        estimate = scored["level"][0]
        own = int(np.argmax(estimate))
        fixed = ideal[0 if arm=="signed" else 1]
        row = dict(needed=threshold(float(estimate[own]),n),
                   fixed=threshold(float(estimate[fixed]),n),
                   common=threshold(float(estimate[common]),n),
                   repeat_error=float(abs(previous[:,4]-trace[:,4]).max()),
                   measured=scored["motion"][0].tolist(), peak=float(scored["speed"][0]),
                   smooth=bool(scored["smooth"][0]), angle=float(scored["max_angle"][0]),
                   alternate=alternate(trace,n))
        if arm in m.BODIES and tool=="rigid" and receipt < .01:
            row["stop"] = tails(u,arm,n,limit,corrected)
        outputs[name] = row
    return dict(period_reads=n/4, peak_step=abs(delta).max(0).tolist(),
                peak_change=abs(np.diff(delta,axis=0)).max(0).tolist(), low=u[0].min(0).tolist(),
                high=u[0].max(0).tolist(), step_rms=np.sqrt(np.mean(velocity**2,axis=0)).tolist(),
                cases=outputs, passes=all(r["smooth"] and r["needed"] is not None and r["needed"]<=.75
                                         for r in outputs.values()))


def run(corrected=True):
    start = process_time()
    prefix = "full_" if corrected else ""
    base = json.loads((m.ROOT/(prefix+"screen.json")).read_bytes())
    cut = np.asarray(base["profiles"]["summary"]["all"]["measured"][1][2:])
    selected = {name:stress(name,values["smooth"],cut,corrected)
                for name,values in base["best"].items() if values["smooth"]}
    floors = {str(e):universal_floor(.045,e) for e in (.6,.65,.7,.75)}
    save(prefix+"stress.json",dict(floors=floors, finalists=selected))
    print("Stress CPU seconds",round(process_time()-start,3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short", action="store_true")
    run(not parser.parse_args().short)
