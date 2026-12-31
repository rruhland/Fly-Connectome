"""High-workspace acquisition from historical movement, using the CL2133 optical teacher."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_reach138_precuts as archive, shared_reach138_geometry as geometry
from . import shared_reach138_online as installed
from .shared_reach138_cases import ROOT,read,write,prior
from .long_rally133_fit import dot,delivered

OUT = ROOT/"arc-pilot.json.gz"
base = installed.base


def solve(x,body,limits,model,calibration,center,front,steps,depth):
    """CL2133 fit with cross-table aim, lateral reach tolerance and depth reserve."""
    arm,shift = body
    _,lo,hi = limits
    incoming = x[:,3:6]
    accel = [0.,0.,-9.81]-.13*np.linalg.norm(incoming,axis=1,keepdims=True)*incoming
    entry = np.column_stack((x[:,0],np.full(len(x),-1.53),x[:,1]))
    cap = np.maximum(.017,calibration["signed"])
    lag = calibration["lag"]
    impact = calibration["impact"]
    scale = np.array([.49,.48,.33,.46,.43,.027,.023,.025,.036,.025,4.0,.14,.30,.25])
    vbound = np.array([[.044,.034,.036,.043,.043],[.044,.019,.021,.035,.043]])
    nominal = np.column_stack((center,np.tile([.665,-.38,depth],(len(x),1))))

    def loss(u,apply):
        r = len(u)//len(x)
        def expand(x):
            return np.repeat(x,r,axis=0) if r>1 else x
        p = expand(nominal)+u*scale
        request,speed,dt = p[:,:5],p[:,5:10],p[:,10:11]/60.
        t = (expand(x[:,2:3])+dt)*60.
        if apply:
            q,v,error,jerk = delivered(model,x,p[:,:11],t)
        else:
            q,v = request+lag[0]+lag[1]*speed,speed
        ball = expand(entry)+dt*(expand(incoming)+.5*dt*expand(accel))
        velocity = expand(incoming)+dt*expand(accel)
        face,past,future = np.split(arm.pose(np.vstack((q,q-.5*v,q+.5*v))),3)
        sign = 1. if front else -1.
        norm = face[:,3:]*sign
        motion = (future-past)*60.
        gap = ball-face[:,:3]-shift
        depth = dot(gap,norm)
        radius = gap-depth*norm
        def leaving(delta,normal):
            push = dot(motion[:,:3],normal)-dot(delta,motion[:,3:])*sign
            return impact[0]*velocity+normal*(impact[1]*push+impact[2]*dot(normal,velocity))
        leave = leaving(gap,norm)
        duration = p[:,11:12]
        travel = -np.expm1(-.54*duration)/.54
        aim = np.column_stack((p[:,12:],.78+9.81*(duration-travel)/.54))
        target = (aim-ball)/travel
        gap_floor = face[:,2:3]+shift[2]-.76-.076*np.sqrt(np.maximum(0.,1.-norm[:,2:3]**2))
        distance = np.clip(-ball[:,1:2]/np.maximum(.6,leave[:,1:2]),0.,1.)
        net = ball[:,2:3]+leave[:,2:3]*distance-9.81*(-np.log1p(-.54*distance)/.54-distance)/.54
        initial = expand(x[:,6:11]+x[:,11:16]*[.75,2.,1.55,.9,.6])
        transit = (request-3.5*speed-expand(x[:,16:21]+x[:,21:]))/np.maximum(1.,t-4.5)
        def debt(reserve):
            need = q-reserve*v-initial
            budget = np.where(need>0.,cap[1],cap[0])*np.maximum(1.,t-reserve-[.8,1.9,1.7,.8,.55])
            return np.maximum(0.,abs(need)-budget)
        path = np.column_stack((request-3.5*speed,request+1.75*speed))
        excess = path-np.clip(path,np.tile(lo+.008,2),np.tile(hi-.008,2))
        transition = []
        if apply:
            transition.extend([error/.023,jerk/.0038,(v-speed)/.008])
        return np.column_stack([
            (depth-.022)/.0022,radius/.033,(leave-target)/.145,.76*u,
            np.maximum(0.,np.linalg.norm(radius,axis=1,keepdims=True)-.056)/.003,
            np.maximum(0.,abs(aim[:,:1])-.54)/.08,
            np.minimum(0.,p[:,13:14]-.56)/.080,
            np.minimum(0.,net-1.095)/.036,np.minimum(0.,leave[:,1:2]-3.15)/.115,
            np.minimum(0.,norm[:,1:2]-.65)/.023,motion[:,3:]/4.3,
            np.minimum(0.,gap_floor-.035)/.007,excess/.0045,
            debt(1.85)/(.033 if apply else .015),debt(3.25)/(.061 if apply else .032),
            np.maximum(0.,abs(transit)-np.where(transit>0.,cap[1],cap[0]))/.010,
            np.maximum(0.,abs(speed)-np.where(speed>0.,vbound[1],vbound[0]))/.0021,
            (transit-speed)/.16,np.minimum(0.,t-7.)/.23,np.maximum(0.,t-39.)/.4,
            (leaving(ball-past[:,:3]-shift,past[:,3:]*sign)-target)/.33,
            (leaving(ball-future[:,:3]-shift,future[:,3:]*sign)-target)/.33,
            *transition])

    def refine(z,n,apply):
        I = np.eye(len(scale))
        damping = np.full((len(x),1,1),3.)
        e = loss(z,apply)
        for _ in range(n):
            probe = (z[:,None]+.00012*I).reshape(-1,len(I))
            J = (loss(probe,apply).reshape(len(z),len(I),-1)-e[:,None])/.00012
            change = np.linalg.solve(J@J.transpose(0,2,1)+damping*I,J@e[:,:,None])[:,:,0]
            y = np.clip(z-change,-1.85,1.85)
            candidate = loss(y,apply)
            better = np.sum(candidate**2,1)<np.sum(e**2,1)
            z[better],e[better] = y[better],candidate[better]
            damping = np.clip(damping*np.where(better,.45,3.8)[:,None,None],.001,1.e7)
        return z,np.sum(e*e,1)

    first,_ = refine(np.zeros_like(nominal),steps[0],False)
    raw,c0 = refine(first.copy(),steps[1],False)
    final,c1 = refine(first.copy(),steps[1],True)
    return np.column_stack(((nominal+scale*raw)[:,:11],c0,(nominal+scale*final)[:,:11],c1))


def features(f):
    return np.r_[1.,(abs(f[0])-.24)/.08,(f[1]-1.29)/.07,(f[2]-.6)/.08,
                 f[3]*np.sign(f[0])/.4,f[5]/.6]


def exemplar(files):
    # Only earlier practice episodes contribute to the posture and high seed.
    samples = read(prior.TRAIN,files)["rows"]
    training = {r["key"]:r for r in read(archive.field.audit.history.OUT,files)["rows"]}
    x,z = [],[]
    for r in samples:
        if r["branch"]!="high_front" or not r["won"]:
            continue
        f = training[r["key"]]["truth"]
        n = r["n"]
        q = np.array(r["q"])
        v = q[n-1]-q[n-2]
        code = np.r_[q[n-1]+.5*v,v,n+.5-60.*f[2]]
        x.append(features(f))
        z.append(base.restore(code,base.direction(f)))
    x,z = np.array(x),np.array(z)
    return np.linalg.solve(x.T@x+np.diag([0.,1.5,4.,4.,5.,5.]),x.T@z)


def guess(w,f):
    return np.clip(features(f),-2.3,2.3)@w


def posture(w,pred):
    center = guess(w,pred)
    goal = center[:5]-3.5*center[5:10]
    goal += [-.20,.16,0.,.095,0.]
    return base.servo.wide.reflect(goal,base.direction(pred))


def staff(files,limits):
    fit = geometry.fit
    files.update([Path(__file__),Path(fit.__file__),fit.CPP,Path(geometry.__file__),
                  Path(base.__file__),Path(installed.__file__),Path(geometry.test.__file__)])
    skill = prior.live.load(files)
    w = exemplar(files)
    params = read(fit.ROOT/"pilot.json",files)
    cal = {k:np.array(v) for k,v in params["calibration"].items()}
    weights = np.array(read(fit.response.FIT,files)["weights"])
    model = fit.engine(weights,np.ascontiguousarray(limits))
    def train(x,depth,steps=(20,14)):
        f = x[:,:6].copy()
        f[:,2] += 4./60.
        center = np.array([guess(w,v) for v in f])
        use = np.array_split(np.arange(len(f)),(len(f)+79)//80)
        return np.vstack([solve(x[g],skill.body,limits,model,cal,center[g],True,steps,depth)
                          for g in use]).reshape(len(x),2,12)
    return w,train


def gate(pred):
    return abs(pred[0])>.12 and pred[1]>1.145


def setup(court,w,rows):
    limits = court.limits
    samples = []
    for r in rows:
        if not gate(r["predicted"]):
            continue
        p = r["public"]
        goal = np.clip(posture(w,r["predicted"]),*limits[1:])
        u = geometry.test.settle(r["ref"][0],goal,p["last"],r["pre"]+4,limits)
        cut,fail,q = court.advance(archive.field.audit.history.state(r,"start"),
                                   archive.field.audit.history.state(r,"cut"),u[:-4])
        if fail:
            raise ValueError((r["index"],fail))
        ref = cut["ref"][:5].copy()
        for v in u[-4:]:
            ref = np.clip(ref+limits[0]*v,*limits[1:])
        samples.append(dict(index=r["index"],key=r["key"],branch=r["branch"],goal=goal,cut=cut,
                            prefix=u[-4:],ref=ref,arrival=r["arrival"],truth=r["truth"],
                            predicted=r["predicted"],old=r["old"]))
    return samples


def address(f,ref):
    a,q,side = base.target(np.asarray(f),ref,True)
    return np.r_[a,q,np.zeros(5),q,np.zeros(5)],side


def inputs(row):
    yield "visible",row["arrival"]
    yield "upper",np.array(row["arrival"])+[0.,.029,0.,0.,0.,.076]
    yield "oracle",row["truth"]


def labels(pool,train):
    source,x = [],[]
    for r in pool:
        for name,f in inputs(r):
            key,side = address(f,r["ref"])
            source.append((name,np.array(f),side))
            x.append(key)
    options = [[] for _ in pool]
    for depth in (.67,.89):
        out = train(np.array(x),depth)
        for j,(name,f,side) in enumerate(source):
            for k,proposal in enumerate(out[j]):
                options[j//3].append(dict(name=name,dynamic=k,depth=depth,f=f,
                                            cost=proposal[-1],code=base.restore(proposal[:11],side)))
    return options


def grade(court,files,pool,options):
    for j,(r,attempts) in enumerate(zip(pool,options,strict=True)):
        tape = []
        for v in attempts:
            tail = base.servo.rates(v["code"],v["f"],r["ref"],r["prefix"][-1],court.limits)
            tape.append(np.vstack((r["prefix"],tail)))
        result = geometry.probe.batch(court,r["cut"],np.array(tape),files)
        for i,v in enumerate(attempts):
            v.update(won=bool(result["legal"][i]),hit=bool(result["approach"][i,18]==1))
            if v["hit"]:
                v.update(radius=result["exit"][i,8],landing=result["landing"][i,:2],
                         departure=result["exit"][i,2:5])
        r["options"] = attempts
        if j%50==49 or j==len(pool)-1:
            print(j+1,np.sum([[int(z["won"]) for z in h["options"]] for h in pool[:j+1]],axis=0),
                  process_time(),flush=True)


def run():
    files = {Path(__file__),Path(archive.__file__)}
    rows = read(archive.OUT,files)["rows"]
    with prior.match.native(files) as court:
        w,train = staff(files,court.limits)
        pool = setup(court,w,rows)
        print(len(pool),sum(r["old"] for r in pool),process_time(),flush=True)
        options = labels(pool,train)
        grade(court,files,pool,options)
    write(OUT,files,rows=pool,posture=w,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
