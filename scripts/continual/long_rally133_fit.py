"""CL2133. Offline practice only. No simulator state, gradients or deployment search."""
from pathlib import Path
import ctypes as ct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import process_time
import numpy as np

from . import long_rally133 as motor, long_rally133_response as response
from . import match_skill126_fit as empirical
from .long_rally133_cases import live,TRAIN,ROOT,write,read,K

CPP = Path(__file__).with_name("long_rally133_response.cpp")


def engine(weights,limits):
    with TemporaryDirectory() as location:
        lib = Path(location)/"response.so"
        subprocess.run(["g++","-O3","-ffast-math","-std=c++17","-fPIC","-shared",
                        str(CPP),"-o",str(lib)],check=True)
        evaluate = ct.CDLL(str(lib)).evaluate
    buf = np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    evaluate.argtypes = [ct.c_int,ct.c_int,buf,buf,buf,buf,buf]
    evaluate.restype = None
    def evaluate_array(x,z):
        assert len(z)%len(x)==0 and x.shape[1]==26 and z.shape[1]==11
        output = np.empty((len(z),25))
        evaluate(len(z),len(z)//len(x),np.ascontiguousarray(x),np.ascontiguousarray(z),
                 weights,limits,output)
        return output
    return evaluate_array


def delivered(model,x,z,t):
    a,b,c,d,lag = np.split(model(x,z),5,axis=1)
    fraction = np.clip(t,7.,39.)%1.
    q = b+fraction*(c-b)
    before = b + (fraction-.65)*np.where(fraction<.65,b-a,c-b)
    after = c + (fraction-.35)*np.where(fraction>.35,d-c,c-b)
    return q,(after-before)/1.3,lag,(a-2.*b+c)*(1.-fraction)+(b-2.*c+d)*fraction


def dot(a,b):
    return (a*b).sum(axis=1,keepdims=True)


def solve(x,body,limits,model,calibration,center,front,steps):
    """Fit a joint trajectory for each public input, first ideal then delivered."""
    arm,shift = body
    _,lo,hi = limits
    incoming = x[:,3:6]
    accel = [0.,0.,-9.81]-.13*np.linalg.norm(incoming,axis=1,keepdims=True)*incoming
    entry = np.column_stack((x[:,0],np.full(len(x),-1.53),x[:,1]))
    cap = np.maximum(.017,calibration["signed"])
    lag = calibration["lag"]
    impact = calibration["impact"]
    scale = np.array([.72,.69,.69,.81,.69,.036,.026,.027,.037,.032,5.5,.15,.38,.33])
    vbound = np.array([[.039,.031,.034,.041,.04],[.039,.018,.021,.035,.04]])
    nominal = np.column_stack((center,np.tile([.69,0.,.67],(len(x),1))))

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
            (depth-.022)/.002,radius/.015,(leave-target)/.112,.55*u,
            np.minimum(0.,net-1.095)/.036,np.minimum(0.,leave[:,1:2]-2.9)/.085,
            np.minimum(0.,norm[:,1:2]-.65)/.023,motion[:,3:]/4.3,
            np.minimum(0.,gap_floor-.035)/.007,excess/.0045,
            debt(1.85)/(.033 if apply else .015),debt(3.25)/(.061 if apply else .032),
            np.maximum(0.,abs(transit)-np.where(transit>0.,cap[1],cap[0]))/.010,
            np.maximum(0.,abs(speed)-np.where(speed>0.,vbound[1],vbound[0]))/.0021,
            (transit-speed)/.095,np.minimum(0.,t-7.)/.23,np.maximum(0.,t-39.)/.4,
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


def train(name):
    files = {Path(__file__),CPP,Path(motor.__file__),Path(response.__file__),Path(empirical.__file__),
             Path(empirical.eye.__file__),Path(empirical.approach.__file__),Path(empirical.acquisition.__file__)}
    rows = read(TRAIN,files)["rows"]
    weights = np.asarray(read(response.FIT,files)["weights"])
    skill = live.load(files)
    limits = np.ascontiguousarray(empirical.acquisition.ingredients(files)[2])
    model = engine(weights,limits)
    _,_,calibration = empirical.calibration(rows,skill.body)
    print(calibration,flush=True)
    data = [[],[]]
    for s in rows:
        q = np.asarray(s["q"])
        x,side,front = motor.key(s["predicted"],q[K],q[K-1],s["ref"][K],
                                 np.asarray(s["prior"])[K-1],limits[0])
        data[front].append(x)
    rng = np.random.default_rng(2133001)
    replicates = {"pilot":6,"full":30}[name]
    save = dict(limits=limits)
    info = {}
    for i,examples in enumerate(data):
        bank = skill.banks[i]
        upper = [s for s in rows if s["branch"]==("high_front" if i else "high_rear") and s["won"]]
        observed = []
        for s in upper:
            n = s["n"]-1
            q = np.asarray(s["q"])
            side = np.sign(s["predicted"][0])
            v = (q[n]-q[n-1])*[side,1.,1.,1.,side]
            observed.append(np.r_[motor.wide.reflect(q[n],side)+.5*v,v,n+.5-60.*s["predicted"][2]])
        high = np.median(observed,axis=0)
        low = np.median(bank.values,axis=0)
        x = np.repeat(examples,replicates,axis=0)
        jitter = rng.normal(size=x.shape)*[.039,.031,.021,.25,.29,.30,
                 .061,.052,.062,.045,.057,.004,.005,.004,.004,.004,
                 .027,.026,.028,.022,.021,.004,.005,.004,.004,.004]
        jitter[:,16:21] += .78*jitter[:,6:11]
        jitter[::replicates] = 0.
        x += jitter
        x[:,0] = np.maximum(x[:,0],-.015)
        level = np.clip((x[:,1:2]-1.028)/.21,0.,1.)
        center = low+(high-low)*level
        print(i,len(x),low,high,flush=True)
        blocks = np.array_split(np.arange(len(x)),(len(x)+95)//96)
        output = np.vstack([solve(x[j],skill.body,limits,model,calibration,center[j],bool(i),(14,10))
                            for j in blocks])
        t = str(i)
        save.update({"k"+t:x,"direct"+t:output[:,:11],"cdirect"+t:output[:,11],
                     "delivered"+t:output[:,12:23],"cdelivered"+t:output[:,23]})
        info[t] = dict(n=len(x),high=high,low=low,
                       quantiles=np.quantile(output[:,[11,23]],[.10,.5,.9,.95,.99],axis=0))
        print(info[t],process_time(),flush=True)
    assert all(np.isfinite(q).all() for q in save.values())
    bank = ROOT/f"{name}.npz"
    with bank.open("xb") as stream:
        np.savez_compressed(stream,**save)
    write(ROOT/f"{name}.json",files|{bank},info=info,calibration=calibration,cpu=process_time())


if __name__=="__main__":
    train(sys.argv[1])
