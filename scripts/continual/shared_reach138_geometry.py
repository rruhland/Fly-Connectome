"""Static posture feasibility after a public prefix. Offline teacher comparison only."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_reach138_belief as forecast, shared_reach138_probe as probe
from . import shared_reach138_stance as test
from .shared_reach138_flights import state,practice
from .shared_reach138_cases import ROOT,read,write,prior

OUT = ROOT/"geometry.json.gz"
fit = probe.pilot
motor = fit.motor


def goal(f,front):
    x,z = f[:2]
    level = np.clip((z-.995)/.25,0.,1.)
    if front:
        center = np.array([.74+1.42*abs(x),-.94,-.29,1.50,.66+.85*abs(x)])
        center += level*np.array([.21,.34,-.64,-.87,.07])
        center[-1] -= .7367
        return motor.wide.reflect(center,1 if x>=0 else -1)
    return np.array([-1.95*x,-1.53+.54*level,-1.50+.13*level,1.30-.73*level,
                     -.7367+x*(1.93+level*.78)])


def teacher(files,limits):
    files.update([Path(fit.__file__),Path(motor.__file__),Path(probe.__file__),
                  Path(test.__file__),fit.CPP])
    model = read(fit.ROOT/"pilot.json",files)
    w = np.asarray(read(fit.response.FIT,files)["weights"])
    prior_skill = prior.live.load(files)
    response = fit.engine(w,np.ascontiguousarray(limits))
    params = {k:np.array(v) for k,v in model["calibration"].items()}
    def solve(x,front,n=(16,12)):
        lo,hi = (np.array(model["info"][str(int(front))][k]) for k in ("low","high"))
        centers = lo+(hi-lo)*np.clip((x[:,1:2]-1.028)/.21,0.,1.)
        blocks = np.array_split(np.arange(len(x)),(len(x)+95)//96)
        return np.vstack([fit.solve(x[j],prior_skill.body,limits,response,params,centers[j],front,n)
                          for j in blocks]).reshape(len(x),2,12)
    return solve,prior_skill


def optical(p,skill):
    glimpse = motor.wide.vision.glimpse(p["f"],p["post"][:5])
    if glimpse is None:
        return np.array(p["f"])
    return skill.eye.predict(glimpse)


def keys(f,last,ref,q,prev,step,front):
    d = np.sign(ref[0]) if front else np.sign(f[0])
    side = 1. if d>=0 else -1.
    a = np.r_[np.asarray(f)*[side,1.,1.,side,1.,1.],motor.wide.reflect(q,side),
              (q-prev)*[side,1.,1.,1.,side],motor.wide.reflect(ref,side),
              last*step*[side,1.,1.,1.,side]]
    return a,side


def generate(files,rows,court,limits):
    early = forecast.load(files)
    teacher_fit,skill = teacher(files,limits)
    step,lo,hi = limits
    for front in (False,True):
        pool = []
        for i,r in enumerate(rows):
            p = r["public"]
            pred = early.predict(p["visible"],p["overhead"])
            aim = goal(pred,front)
            u = test.settle(r["ref"][0],aim,p["last"],r["pre"]+4,limits)
            cut,fault,q = court.advance(state(r,"start"),state(r,"cut"),u[:-4])
            row = dict(index=r["index"],key=r["key"],won=r["won"],branch=r["branch"],
                       early=pred,front=front,goal=aim,fault=fault,truth=r["truth"])
            if fault:
                print("fault",r["index"],fault,flush=True)
                yield row
                continue
            row.update(cueq=q[-1],cueref=cut["ref"][:5],optical=optical(p,skill))
            ref = cut["ref"][:5].copy()
            for v in u[-4:]:
                ref = np.clip(ref+step*v,lo,hi)
            options = []
            for k in (0,4):
                for name in ("truth","optical") if k else ("truth",):
                    f = np.array(row[name])
                    f[2] += (4.-k)/60.
                    a,side = (keys(f,u[-1],ref,ref,ref,step,front) if k else
                              keys(f,u[-5],cut["ref"][:5],q[-1],q[-2],step,front))
                    a[2] -= 4./60.
                    options.append(dict(k=k,source=name,x=a,side=side,f=f))
            pool.append((row,cut,u,ref,options))
        print("solving",front,len(pool),process_time(),flush=True)
        out = teacher_fit(np.array([s["x"] for *_,choices in pool for s in choices]),front)
        groups = out.reshape(len(pool),-1,2,12)
        wins = []
        for j,(row,cut,u,ref,choices) in enumerate(pool):
            tapes = []
            trials = []
            for a,options in zip(choices,groups[j]):
                k = a["k"]
                for n,option in enumerate(options):
                    code = option[:11].copy()
                    side = a["side"]
                    code[:5] = motor.wide.reflect(code[:5],side)
                    code[5:10] *= [side,1.,1.,1.,side]
                    initial,last = (ref,u[-1]) if k else (cut["ref"][:5],u[-5])
                    tail = motor.rates(code,a["f"],initial,last,limits)
                    tapes.append(np.vstack((u[-4:][:k],tail,np.zeros((4-k,5)))))
                    trials.append(dict(k=k,source=a["source"],dynamic=n,code=code,cost=option[11]))
            result = probe.batch(court,cut,np.array(tapes),files)
            for k,v in enumerate(trials):
                v.update(legal=bool(result["legal"][k]),hit=bool(result["approach"][k,18]==1))
                if v["hit"]:
                    v.update(radius=result["exit"][k,8],landing=result["landing"][k,:2])
            row.update(options=trials)
            wins.append(result["legal"])
            if j%100==99:
                print(j,front,np.sum(wins,axis=0),process_time(),flush=True)
            yield row
        print(front,np.sum(wins,axis=0),process_time(),flush=True)


def run():
    files = {Path(__file__)}
    rows = [t for t in practice(files) if t["index"][0]=="2095"]
    with prior.match.native(files) as court:
        pool = list(generate(files,rows,court,court.limits))
    write(OUT,files,rows=pool,cpu=process_time())
    print(len(pool),process_time(),flush=True)


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
