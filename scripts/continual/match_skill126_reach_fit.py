"""Two physically different approaches trained from the same public practice."""
from pathlib import Path
from time import process_time
import numpy as np

from . import match_skill126_fit as prior
from .match_skill126_fit import ROOT, PRACTICE, live, read, write

BANK = ROOT/"reach.npz"
META = ROOT/"reach.json"
PLAN = ROOT/"WORKSPACE.md"


def practice(body, limits, parameters, keys, origin, front):
    arm, shift = body
    lo, hi = limits[1:]
    f, initial, reference = np.split(keys,[6,11],axis=1)
    coef, cap, lag = (parameters[k] for k in ("impact","signed","lag"))
    nominal = np.r_[origin,.684,0.,.66]
    scale = np.array([.7,.7,.61,.9,.7,.037,.026,.030,.036,.035,6.,.14,.39,.35])
    ball = np.column_stack((f[:,0],np.full(len(keys),-1.53),f[:,1]))
    inbound = f[:,3:]
    accel = [0.,0.,-9.81]-.13*np.linalg.norm(inbound,axis=1,keepdims=True)*inbound
    bound = np.array([[.040,.033,.034,.042,.039],[.040,.018,.022,.034,.039]])
    def dot(a,b):
        return (a*b).sum(1, keepdims=True)
    def loss(z):
        repeat = len(z)//len(keys)
        def expand(a):
            return a if repeat == 1 else np.repeat(a,repeat,axis=0)
        p = nominal + scale*z
        q,v,dt = p[:,:5],p[:,5:10],p[:,10:11]/60.
        left = (expand(f[:,2:3])+dt)*60.
        center = expand(ball)+dt*(expand(inbound)+.5*dt*expand(accel))
        incoming = expand(inbound)+dt*expand(accel)
        face,a,b = np.split(arm.pose(np.vstack((q,q-.50*v,q+.50*v))),3)
        rate = (b-a)*60.
        sign = np.sign(face[:,4:5])
        norm = face[:,3:]*sign
        gap = center-face[:,:3]-shift
        depth = dot(gap,norm)
        radius = gap-depth*norm
        def launch(n,delta):
            pressure = dot(rate[:,:3],n)-dot(delta,rate[:,3:])*sign
            return coef[0]*incoming+n*(coef[1]*pressure+coef[2]*dot(n,incoming))
        leave = launch(norm,gap)
        duration = p[:,11:12]
        width = -np.expm1(-.54*duration)/.54
        aim = np.column_stack((p[:,12:],.78+9.81*(duration-width)/.54))
        target = (aim-center)/width
        cross = np.clip(-center[:,1:2]/np.maximum(.6,leave[:,1:2]),0.,1.)
        net = center[:,2:3]+leave[:,2:3]*cross-9.81*(-np.log1p(-.54*cross)/.54-cross)/.54
        qref = q-lag[0]-lag[1]*v
        transit = (qref - 2.55*v - expand(reference))/np.maximum(1.,left-3.55)
        def debt(t):
            distance = q-t*v-expand(initial)
            limit = np.where(distance>0.,cap[1],cap[0])
            return np.maximum(0.,abs(distance)-limit*np.maximum(1.,left-t-[.5,1.,.72,.38,.34]))
        gap_floor = face[:,2:3]+shift[2]-.76-.076*np.sqrt(np.maximum(0.,1.-norm[:,2:3]**2))
        path = np.column_stack((qref-2.55*v,qref+1.75*v))
        excess = path - np.clip(path,np.tile(lo+.005,2),np.tile(hi-.005,2))
        return np.column_stack([
            (depth-.022)/.002, radius/.017, np.maximum(0.,np.sqrt(dot(radius,radius))-.045)/.007,
            (leave-target)/.10,.53*z, excess/.005, debt(1.45)/.013,debt(2.65)/.032,
            np.maximum(0.,abs(transit)-np.where(transit>0.,cap[1],cap[0]))/.008,
            np.maximum(0.,abs(v)-np.where(v>0.,bound[1],bound[0]))/.0017,
            np.minimum(0.,norm[:,1:2]-.60)/.015,rate[:,3:]/4.4,
            np.minimum(0.,net-1.075)/.033,np.minimum(0.,leave[:,1:2]-2.80)/.10,
            np.minimum(0.,gap_floor-.030)/.006,np.minimum(0.,left-8.)/.26,
            np.maximum(0.,left-41.)/.44,
            np.maximum(0.,abs(p[:,12:13])-.44)/.055,
            np.maximum(0.,abs(p[:,13:14]-.66)-.44)/.055,
            (launch(a[:,3:]*sign,center-a[:,:3]-shift)-target)/.29,
            (launch(b[:,3:]*sign,center-b[:,:3]-shift)-target)/.29])
    z = np.zeros((len(keys),len(scale)))
    I = np.eye(len(scale))
    damping = np.full((len(z),1,1),2.6)
    for _ in range(24):
        e = loss(z)
        probe = (z[:,None]+.0001*I).reshape(-1,len(I))
        j = (loss(probe).reshape(len(z),len(I),-1)-e[:,None])/.0001
        step = np.linalg.solve(j@j.transpose(0,2,1)+damping*I,j@e[:,:,None])[:,:,0]
        y = np.clip(z-step,-1.9,1.9)
        better = np.sum(loss(y)**2,1)<np.sum(e**2,1)
        z[better] = y[better]
        damping = np.clip(damping*np.where(better,.44,3.4)[:,None,None],.001,1.e7)
    return (nominal+scale*z)[:,:11],np.sum(loss(z)**2,1)


def run():
    files = {PLAN,Path(__file__)}
    read(prior.FIT,files)
    rows = read(PRACTICE,files)["rows"]
    skill = live.load(files)
    limits = np.load(prior.MODEL)["limits"]
    keys, median, parameters = prior.calibration(rows,skill.body)
    # Include exact starts and available travel at +4. Use the public repaired
    # exposure to broaden the initial bank, not as a future observation in play.
    early = []
    for r in rows:
        p = r["public"]
        x,side = prior.key(r["predicted"],p["q"],p["prev"],p["ref"],p["last"])
        x[2] += 4./60.
        early.append(x)
    rng = np.random.default_rng(2126002)
    bank = dict(lag=parameters["lag"], limits=limits)
    report = {}
    for index in ("0","1"):
        front = index=="1"
        base = np.vstack((early,keys))
        if front:
            base = base[(base[:,6] > -.18) & (base[:,8] > -1.24)]
        rep = 30 if front else 16
        base = np.repeat(base,rep,axis=0)
        jitter = rng.normal(size=base.shape)*[.042,.036,.020,.28,.28,.30,.076,.061,.063,.045,.063,
                                            .042,.046,.052,.046,.048]
        jitter[:,11:] += .65*jitter[:,6:11]
        jitter[::rep] = 0.
        base += jitter
        base[:,0] = np.maximum(base[:,0],-.02)
        center = np.median(skill.banks[1].values,axis=0) if front else median
        values,costs = zip(*(practice(skill.body,limits,parameters,b,center,front)
                            for b in np.array_split(base,(len(base)+127)//128)),strict=True)
        bank["k"+index],bank["v"+index],bank["c"+index] = base,np.vstack(values),np.concatenate(costs)
        report[index] = dict(n=len(base),cost=np.quantile(bank["c"+index],[.1,.5,.9,.95,.99]))
        print(index,report[index],process_time(),flush=True)
    assert all(np.isfinite(t).all() for t in bank.values())
    with BANK.open("xb") as stream:
        np.savez_compressed(stream,**bank)
    write(META,files|{BANK},report=report,cpu=process_time())


if __name__=="__main__":
    run()
