"""Finite optical practice on historical approaches, outside deployed control."""
from pathlib import Path
from time import process_time

import numpy as np
from . import rally_contact94 as eye, rally_pressure01 as approach
from . import rally_shift82_trial as acquisition
from .match_skill126_cases import PRACTICE, ROOT, read, write, live

MODEL = ROOT / "timed.npz"
FIT = ROOT / "timed.json"
ROLL = live.motor.ZERO
K = live.motor.K


def reflect(q, side):
    return live.motor.reflect(q, side)


def key(f, q, prev, ref, last):
    side = -1. if f[0] < 0. else 1.
    x = np.asarray(f)*[side, 1., 1., side, 1., 1.]
    x[2] -= K/60.
    q = np.asarray(q)
    initial = q + (q - prev)*[.6, 1.5, .9, .45, .35]
    request = np.asarray(ref) + np.asarray(last)*5.2/60.
    return np.r_[x, reflect(initial, side), reflect(request, side)], side


def calibration(rows, body):
    keys, poses, strikes, exits, samples = [], [], [], [], []
    for row in rows:
        q, ref = np.asarray(row["q"]), np.asarray(row["ref"])
        f, k = row["predicted"], row["n"]
        a, side = key(f, q[K], q[K-1], ref[K], row["prior"][K-1])
        keys.append(a)
        axes = np.array([side, 1., 1., 1., side])
        v, u = np.diff(q[:k], axis=0)*axes, np.diff(ref[:k], axis=0)*axes
        samples.extend(np.stack((v[1:], u[1:], (q[2:k]-ref[2:k])*axes, np.diff(u, axis=0)), axis=1))
        if not row["hit"]:
            continue
        t = eye.label(body, row["x"], q)
        if not t or np.linalg.norm(t["error"]) > .055:
            continue
        z = approach.observed(t, dict(q=q))
        if row["won"]:
            poses.append(np.r_[reflect(z[:5],side), z[5:10]*axes, z[10]])
        out = approach.outgoing([(None, x) for x in row["x"]], t["contact"])
        if out is None:
            continue
        v = np.asarray(t["f"][3:])
        inbound = v + ([0.,0.,-9.81]-.13*np.linalg.norm(v)*v)*z[10]/60.
        p, b = eye.basis(body, np.stack([z[:5], z[:5]+.01*z[5:10]]))
        normal = p[3:]*np.sign(p[4])
        rate = (b-p)*6000.
        gap = eye.at(t["f"], t["contact"]) - p[:3]
        drive = rate[:3]@normal - gap@rate[3:]*np.sign(p[4])
        strikes.append(np.stack([inbound, drive*normal, (normal@inbound)*normal], axis=1))
        exits.append(out)
    x = np.concatenate(strikes)
    y = np.concatenate(exits)
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    v, u, lag, acc = np.array(samples).transpose(1, 0, 2)
    # A near-constant reference rate sustains contact. Learn the small tracking delay
    # within this region separately from the reachable rate over larger distances.
    matched = (abs(v-u)<.003) & (abs(acc)<.003) & (abs(lag)<.009)
    theta = []
    for j in range(5):
        keep = matched[:, j]
        xj = np.column_stack([np.ones(keep.sum()), u[keep, j]])
        theta.append(np.linalg.lstsq(xj, lag[keep,j], rcond=None)[0])
    cap = np.quantile(abs(v), .978, axis=0)
    # Approximate speed envelopes with stronger gravity effects on the shoulder.
    signed = np.minimum([np.quantile(-v,.985,axis=0),np.quantile(v,.985,axis=0)],
                        [[.043,.047,.053,.046,.043],[.043,.022,.026,.034,.043]])
    # Symmetric pan and roll, which were folded in the training set.
    signed[:, [0,4]] = np.minimum(cap[[0,4]], .043)
    return (np.array(keys), np.median(poses, axis=0),
            dict(impact=coef, examples=len(strikes), departure=np.quantile((y-x@coef).reshape(-1,3),
                 [.1,.5,.9], axis=0), signed=signed, lag=np.asarray(theta).T,
                 transition_count=len(v), steady=matched.sum(0)))


def solve(body, limits, median, keys, calibration, timed, steps=25):
    """Fit simultaneous contact pose/rate/time with a shared departure through adjacent phases."""
    arm, shift = body
    lo, hi = limits[1:]
    f, initial, reference = np.split(keys, [6,11], axis=1)
    coefficient, cap, lag = [calibration[k] for k in ("impact","signed","lag")]
    nominal = np.r_[median,.68,0.,.70]
    scale = np.array([.62,.68,.51,.92,.68,.032,.023,.026,.034,.030,5.,.145,.37,.31])
    vbound = np.array([.038,.0155,.020,.031,.035])
    start = np.column_stack((f[:,0], np.full(len(f), -1.53), f[:,1]))
    incoming = f[:,3:]
    drag = [0.,0.,-9.81] - .13*np.linalg.norm(incoming,axis=1,keepdims=True)*incoming
    speed_cap = np.maximum(.015, cap)
    def dot(a, b):
        return np.sum(a*b, axis=1, keepdims=True)

    def residual(u):
        r = len(u)//len(keys)
        def expand(x):
            return x if r == 1 else x.repeat(r, axis=0)
        a = nominal + scale*u
        q, v, dt = a[:, :5], a[:, 5:10], a[:, 10:11]/60.
        left = 60.*(expand(f[:,2:3])+dt)
        duration = a[:,11:12]
        distance = -np.expm1(-.54*duration)/.54
        aim = np.column_stack((a[:,12:], .78+9.81*(duration-distance)/.54))
        center = expand(start) + dt*(expand(incoming)+.5*dt*expand(drag))
        inbound = expand(incoming) + dt*expand(drag)
        # Velocity at a patch on the face, estimated by symmetric optical poses.
        split = np.split(arm.pose(np.vstack([q, q-.52*v, q+.52*v])),3)
        p, before, after = split
        motion = (after-before)*60./1.04
        sign = np.sign(p[:,4:5])
        normal = p[:,3:]*sign
        gap = center-p[:,:3]-shift
        projected = dot(gap,normal)
        radius = gap - projected*normal
        def departure(norm,delta,velocity):
            drive = dot(motion[:,:3], norm) - dot(delta,motion[:,3:])*sign
            return coefficient[0]*velocity + norm*(coefficient[1]*drive + coefficient[2]*dot(norm,velocity))
        leave = departure(normal, gap, inbound)
        target = (aim-center)/distance
        tnet = np.clip(-center[:,1:2]/np.maximum(.6,leave[:,1:2]),0.,1.)
        net = center[:,2:3]+leave[:,2:3]*tnet-9.81*(-np.log1p(-.54*tnet)/.54-tnet)/.54
        # Control requires terminal rates to be present before, through and after
        # contact. The reference and measured arm do not necessarily start together.
        qref = q-lag[0]-v*lag[1]
        def debt(reserve):
            need = q - reserve*v - expand(initial)
            limit = np.where(need>0., speed_cap[1], speed_cap[0])
            budget = np.maximum(1., left-reserve-np.array([.43,.83,.57,.3,.32]))
            return np.maximum(0., abs(need) - limit*budget)
        transit = (qref - 3.5*v - expand(reference))/np.maximum(1.,left-4.5)
        refcap = np.where(transit>0.,speed_cap[1],speed_cap[0])
        path = np.column_stack((qref-3.5*v,qref+2.*v))
        excess = path-np.clip(path,np.tile(lo+.008,2),np.tile(hi-.008,2))
        rim = p[:,2:3]+shift[2]-.76-.076*np.sqrt(np.maximum(0.,1.-normal[:,2:3]**2))
        temporal = []
        if timed:
            # Arrival time uncertainty is ~0.5 reads near the practice 90th percentile.
            # At earlier/later contact times the same ball occupies a nearby patch.
            for position, change in ((before,-.52),(after,.52)):
                n = position[:,3:]*sign
                delta = center-position[:,:3]-shift
                tangent = delta-n*dot(delta,n)
                error = departure(n, tangent+.022*n, inbound)-target
                temporal.extend([error/.255,tangent/.040])
        return np.column_stack([
            (projected-.022)/.002,radius/.014,(leave-target)/.118,.62*u,
            np.minimum(0.,net-1.10)/.032,np.minimum(0.,leave[:,1:2]-2.95)/.095,
            np.minimum(0.,normal[:,1:2]-.67)/.024, motion[:,3:]/4.8,
            np.minimum(0.,rim-.039)/.008, excess/.0045,
            debt(2.)/.012, debt(3.5)/.030,
            np.maximum(0.,abs(transit)-refcap)/.006,
            np.maximum(0.,abs(v)-vbound)/.0015, (transit-v)/.087,
            np.minimum(0.,left-8.)/.23, np.maximum(0.,left-38.)/.53, *temporal])

    z = np.zeros((len(keys), len(scale)))
    I = np.eye(len(scale))
    damping = np.full((len(keys),1,1), 3.)
    for _ in range(steps):
        err = residual(z)
        probes = (z[:,None]+.0001*I).reshape(-1,len(I))
        j = (residual(probes).reshape(len(z),len(I),-1)-err[:,None])/.0001
        d = np.linalg.solve(j@j.transpose(0,2,1)+damping*I,j@err[:,:,None])[:,:,0]
        y = np.clip(z-d,-1.75,1.75)
        better = np.sum(residual(y)**2,1)<np.sum(err**2,1)
        z[better] = y[better]
        damping = np.clip(damping*np.where(better,.47,3.5)[:,None,None],.001,1.e7)
    return (nominal+scale*z)[:,:11],np.sum(residual(z)**2,1)


def fit():
    files = {Path(__file__), Path(eye.__file__), Path(approach.__file__), Path(acquisition.__file__)}
    data = read(PRACTICE, files)
    arm, shift, limits = acquisition.ingredients(files)
    body = arm, shift
    inputs, median, model = calibration(data["rows"], body)
    print("fit", len(inputs), median, model, flush=True)
    repeat = 24
    keys = np.repeat(inputs, repeat, axis=0)
    rng = np.random.default_rng(2126001)
    d = rng.normal(size=keys.shape)*[.035,.029,.018,.28,.27,.29,.049,.038,.046,.029,.046,.035,.032,.035,.026,.035]
    d[:,11:] += .58*d[:,6:11]
    d[::repeat] = 0.
    keys += d
    keys[:,0] = np.maximum(keys[:,0], -.025)
    report = {}
    bank = dict(keys=keys, lag=model["lag"], limits=limits)
    for name, timed in (("timed", True),("center",False)):
        outputs, costs = zip(*(solve(body,limits,median,b,model,timed) for b in
                                np.array_split(keys, (len(keys)+127)//128)),strict=True)
        bank["v"+name] = np.vstack(outputs)
        bank["c"+name] = np.concatenate(costs)
        report[name] = np.quantile(bank["c"+name],[.1,.5,.9,.95,.99])
        print(name,report[name],process_time(),flush=True)
    assert all(np.isfinite(z).all() for z in bank.values())
    with MODEL.open("xb") as stream:
        np.savez_compressed(stream,**bank)
    write(FIT,files|{MODEL},model=model,median=median,n=len(keys),cost=report,cpu=process_time())


if __name__ == "__main__":
    fit()
