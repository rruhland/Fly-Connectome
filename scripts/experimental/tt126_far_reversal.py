"""Recognize inbound flight early by solving a causal stereo velocity change point."""

import argparse
from collections import deque

import numpy as np

from . import tt126_reversal_io as data
from .tt126_reversal_io import _hash,_read,_write

DT=data.DT
ROOT=data.ROOT
MODEL=ROOT/"detector.json"
REPORT=ROOT/"comparison.json"
SCALE=np.array([.0037,.0070,.0048])
MAX_PHYSICAL_WINDOW=.20
ADMISSIONS_MS=(50,67,83,100,117,134,167)
GRID=[dict(method="piece",sigma=s,residual=r,split_gain=g)
      for s in (.42,.68,1.00) for r in (1.35,2.2) for g in (13.,27.)]+[
      dict(method="secant",speed=s,margin=m,allow_mixed=b)
      for s in (2.6,3.2,3.8) for m in (.65,1.15) for b in (False,True)]


def accel(v):
    return np.array([0.,0.,-9.81])-.13*np.linalg.norm(v)*v


def solve_split(times,points):
    """Fit a shared position and independent signed velocity on both sides."""
    s0=(points[2]-points[0])/(times[2]-times[0])
    st=(points[-1]-points[-2])/(times[-1]-times[-2])
    aa,bb=accel(s0),accel(st)
    # One smooth outgoing arc is the no-collision rival hypothesis.
    sides=np.c_[np.ones(len(times)),times]
    nullpoints=points-.5*times[:,None]**2*aa
    null=(nullpoints-sides@np.linalg.lstsq(sides,nullpoints,rcond=None)[0])/SCALE
    null_loss=np.sum(null**2)
    result=[]
    for split in (len(times)-1,len(times)-2,len(times)-3):
        if split<3:continue
        for frac in (.09,.23,.38,.53,.68,.82,.95):
            tau=(1-frac)*times[split-1]+frac*times[split]
            u=times-tau
            before=u<=0.
            design=np.c_[np.ones(len(times)),u*before,u*(~before)]
            curve=.5*u[:,None]**2*np.where(before[:,None],aa,bb)
            y=points-curve
            b=np.linalg.lstsq(design,y,rcond=None)[0]
            pv=b[2]+bb*(-tau)
            if not (.52<b[1,1]<7.5 and -8.6<pv[1]<-1.2 and abs(pv[0])<2.8 and abs(pv[2])<3.8):
                continue
            residual=(y-design@b)/SCALE
            loss=float(np.sum(residual**2))
            p=b[0]+(-tau)*b[2]+.5*tau*tau*bb
            result.append((loss,p,pv,split,tau))
    if not result:return None
    result.sort(key=lambda s:s[0]); vals=np.array([s[0] for s in result])
    # Report how different plausible collision instants change estimated
    # velocity. Fast and late plausible collisions are not averaged away
    # silently and are not available as an independent sensor.
    w=np.exp(-.50*np.minimum(40.,vals-vals[0]));w/=w.sum()
    vs=np.asarray([r[2] for r in result]); vel=w@vs; pos=w@np.asarray([r[1] for r in result])
    spread=np.sqrt(w@np.sum((vs-vel)**2,axis=1))
    return dict(z=np.r_[pos,vel],spread=float(spread),gain=float(null_loss-vals[0]),
                residual=float(np.sqrt(vals[0]/(3*max(1,len(times)-3)))),
                manifold=int(result[0][3]),tau=float(result[0][4]))


def candidates(t,p):
    if len(t)<4 or p[-1][1]<.33:return None,None
    times=np.asarray(t)-t[-1];pts=np.asarray(p)
    speeds=np.diff(pts,axis=0)/np.diff(times)[:,None]
    before=speeds[:-1];new=speeds[-1]
    if not ((before[:,1]>.6).any() and new[1]<-.75):return None,None
    v=new+.5*(times[-1]-times[-2])*accel(new)
    earlier=speeds[-2]
    return solve_split(times,pts),dict(z=np.r_[pts[-1],v],previous=float(earlier[1]),
                                      d=abs(float(earlier[1]-v[1])))


def secant_admitted(other,q):
    return (other is not None and other["z"][4]<-q["speed"] and
            ((q["allow_mixed"] and other["previous"]>1.) or (other["previous"]<-.9 and other["d"]<q["margin"])))


class Detector:
    def __init__(self,conf):
        self.conf=conf;self.p=deque(maxlen=7);self.last_output=None;self.reset_at=-99.
        self.previous_time=-99.

    def update(self,t,p):
        if p is None:return self.predict(t)
        p=np.asarray(p);last=self.previous_time
        self.previous_time=t
        if t-last>2.4/30:self.p.clear()
        self.p.append((t,p))
        if t-self.reset_at>.14 and len(self.p)>=4:
            score,other=candidates(*zip(*self.p))
            q=self.conf
            if q["method"]=="piece":
                admit=score is not None and score["spread"]<=q["sigma"] and score["residual"]<=q["residual"] and score["gain"]>=q["split_gain"]
                z=None if not admit else score["z"]
            else:
                admit=secant_admitted(other,q)
                z=None if not admit else other["z"]
            if z is not None:
                self.reset_at=t;self.last_output=(t,np.asarray(z));return z,True
        if self.last_output is not None and t-self.reset_at<.145:
            # After admission, fit only new points on the known incoming
            # segment. No own-racket or near-table physics change.
            use=[x for x in self.p if x[0]>self.reset_at-.007]
            if len(use)>=3:
                t0=use[-1][0]; ts=np.asarray([v[0]-t0 for v in use]);ps=np.asarray([v[1] for v in use])
                old=self.last_output[1][3:6];c=accel(old); design=np.c_[np.ones(len(ts)),ts]
                b=np.linalg.lstsq(design,ps-.5*ts[:,None]**2*c,rcond=None)[0]
                if np.linalg.norm(b[1]-old)<1.1:self.last_output=(t0,np.r_[b[0],b[1]])
        return self.predict(t)

    def predict(self,t):
        if self.last_output is None or not 0<=t-self.reset_at<.145:return None,False
        when,x=self.last_output
        d=t-when;c=accel(x[3:])
        return np.r_[x[:3]+d*x[3:]+.5*d*d*c,x[3:]+d*c],False


def prepare(row):
    """Cache fit statistics independent of decision thresholds, not of causality."""
    result=[]; buffer=deque(maxlen=7);prev=-99.
    for f in row["frames"]:
        if not f["exposure"] or f["raw"] is None:
            result.append((None,None));continue
        t=f["t"]*DT
        if t-prev>2.4/30:buffer.clear()
        prev=t;buffer.append((t,f["raw"]))
        result.append(candidates(*zip(*buffer)))
    return result


class Cached(Detector):
    def __init__(self,conf,cache):
        super().__init__(conf); self.cache=cache;self.index=0

    def update(self,t,p):
        n=self.index;self.index+=1
        # Replace only the threshold-independent candidate call without
        # re-passing sensing differently to the actual online implementation.
        return self.cached(t,p,self.cache[n])

    def cached(self,t,p,options):
        q=self.conf;pic,sec=options
        if p is not None:
            if t-self.previous_time>2.4/30:self.p.clear()
            self.previous_time=t;self.p.append((t,np.asarray(p)))
        if t-self.reset_at>.14:
            if q["method"]=="piece":
                if pic is not None and pic["spread"]<=q["sigma"] and pic["residual"]<=q["residual"] and pic["gain"]>=q["split_gain"]:
                    self.reset_at=t;self.last_output=(t,pic["z"]);return pic["z"],True
            elif secant_admitted(sec,q):
                self.reset_at=t;self.last_output=(t,sec["z"]);return sec["z"],True
        if p is not None:
            if self.last_output is not None and t-self.reset_at<.145:
                use=[x for x in self.p if x[0]>self.reset_at-.007]
                if len(use)>=3:
                    t0=use[-1][0];ts=np.asarray([x[0]-t0 for x in use]);ps=np.asarray([x[1] for x in use])
                    old=self.last_output[1][3:]; c=accel(old)
                    b=np.linalg.lstsq(np.c_[np.ones(len(ts)),ts],ps-.5*ts[:,None]**2*c,rcond=None)[0]
                    if np.linalg.norm(b[1]-old)<1.1:self.last_output=(t0,np.r_[b[0],b[1]])
        return self.predict(t)


def standard(row):
    armed=True
    out=[]
    for f in row["frames"]:
        z=f["standard"]; valid=z is not None and z[4]<-.9
        start=bool(valid and armed)  # bootstrap the declared natural outgoing launch
        if z is not None and z[4]>.9:armed=True
        if start:armed=False
        out.append((np.array(z) if valid else None,start))
    return out


def earlier_only(row,old,new):
    """Do not replace a later, already agreed incoming fit with our early branch."""
    last=None; stable=False; outcome=[]; armed=True; last_start=-99.
    for f,(x,i),(y,j) in zip(row["frames"],old,new,strict=True):
        z=f["standard"]; t=f["standard_clock"]
        if z is not None and z[4]>.9:
            last=None;stable=False
        if x is not None and x[4]<-1.3 and t is not None and (last is None or t>last[0]+1e-8):
            if last is not None and t-last[0]<=.089 and np.linalg.norm(x[3:]-last[1][3:])<1.45:
                stable=True
            last=t,x
        use=y is not None and not stable
        live=y if use else x
        # The composition still represents one episode. A legacy sign
        # flip shortly after the admitted new arc is not a second reset.
        now=f["t"]*DT; starts=live is not None and live[4]<-.9 and armed
        if starts:armed=False;last_start=now
        elif not use and z is not None and z[4]>.9 and now-last_start>.16:armed=True
        outcome.append((live,bool(starts)))
    return outcome


def oracle(row):
    # Information diagnostic only. Know the real latest completed far-paddle
    # contact, not true velocity. New raw centers must still support an estimate.
    events=[e["time"] for e in row["events"] if e["kind"]=="separation" and e.get("collider")=="rival_racket"]
    result=[]; seen=[];last=None
    for f in row["frames"]:
        t=f["t"]*DT;prev=max((s for s in events if s<=t),default=None)
        if prev!=last:seen=[];last=prev
        if prev is not None and 0.<t-prev<.20 and f["raw"] is not None:seen.append((t,np.asarray(f["raw"])))
        z=None
        if len(seen)>=2 and t-seen[-1][0]<=DT+.001 and t-prev<.22:
            ts=np.asarray([r[0]-t for r in seen]);ps=np.asarray([r[1] for r in seen])
            c=accel((ps[-1]-ps[0])/(ts[-1]-ts[0]))
            b=np.linalg.lstsq(np.c_[np.ones(len(ts)),ts],ps-.5*ts[:,None]**2*c,rcond=None)[0]
            z=np.r_[b[0],b[1]]
        result.append((z,False))
    return result


def evaluate(row,pred):
    times=np.asarray([f["t"]*DT for f in row["frames"]]);truth=np.asarray([f["truth"] for f in row["frames"]])
    actual_hits=np.array([e["time"] for e in row["events"] if e["kind"]=="contact" and e["side"]==-1])
    h=actual_hits[actual_hits+.14<=times[-1]]
    values=np.array([np.full(6,np.nan) if z is None else z for z,_ in pred])
    e1=np.linalg.norm(values[:,:3]-truth[:,:3],axis=1);e2=np.linalg.norm(values[:,3:]-truth[:,3:],axis=1)
    valid=(e1<=.025)&(e2<=.5)&(truth[:,4]<-.9)
    elapsed=times[:,None]-np.asarray(h)[None,:]
    false=[]; good=[]; duplicate=[]; labels=set()
    for i,(z,start) in enumerate(pred):
        if not start:continue
        d=times[i]-actual_hits
        association=np.flatnonzero((d>=0)&(d<=MAX_PHYSICAL_WINDOW))
        if not len(association) or truth[i,4]>=-.9:false.append(float(times[i]))
        else:
            token=int(association[-1])
            if token in labels:duplicate.append(float(times[i]))
            labels.add(token)
        good.append(dict(time=float(times[i]),valid=bool(valid[i]),v_error=None if not np.isfinite(e2[i]) else float(e2[i]),
                         native=bool(len(association) and truth[i,4]<-.9)))
    rows=[]
    for i,s in enumerate(h):
        r=np.flatnonzero((elapsed[:,i]>=.0)&(elapsed[:,i]<=MAX_PHYSICAL_WINDOW));a=np.flatnonzero(valid[r])
        actual=None if not len(a) else float(elapsed[r[a[0]],i])
        t0=np.flatnonzero(np.isfinite(e2[r]))
        rows.append(dict(far=s,first_reliable_s=actual,
                         first_admission_s=None if not len(t0) else float(elapsed[r[t0[0]],i]),
                         earliest_first_admission_v_error=None if not len(t0) else float(e2[r[t0[0]]]),
                         reliability=[bool(np.any(valid[r]&(elapsed[r,i]<=b/1000+1e-8))) for b in ADMISSIONS_MS]))
    return dict(id=row["id"],false=false,duplicate=duplicate,admissions=good,offers=rows)


def runrow(row,conf,cache):
    d=Cached(conf,cache)
    return evaluate(row,[d.update(f["t"]*DT,f["raw"]) for f in row["frames"]])


def summary(rows):
    s=[q for r in rows for q in r["offers"]];a=[q for r in rows for q in r["admissions"]]
    times=[q["first_reliable_s"] for q in s if q["first_reliable_s"] is not None]
    penalties=[min(.21,q["first_reliable_s"]) if q["first_reliable_s"] is not None else .21 for q in s]
    return dict(offers=len(s),admissions=len(a),false_starts=sum(len(r["false"]) for r in rows),
        duplicate_starts=sum(len(r["duplicate"]) for r in rows),
        start_under_budget=sum(q["valid"] for q in a),
        earliest_reliable_ms_median=None if not times else 1000*float(np.median(times)),
        censored_mean_ms=1000*float(np.mean(penalties)),
        reliable_by_ms={str(t):int(sum(v["reliability"][i] for v in s)) for i,t in enumerate(ADMISSIONS_MS)})


def fit():
    d=_read(data.OUT);p=_read(data.PLAN)
    if len(d["rows"])<len(p["development"]):raise ValueError("Complete sealed development data first")
    rows=d["rows"][:len(p["development"])]; caches=[prepare(v) for v in rows]
    old=summary([evaluate(r,standard(r)) for r in rows])
    entries=[]
    for conf in GRID:
        q=summary([runrow(r,conf,c) for r,c in zip(rows,caches,strict=True)])
        entries.append(dict(config=conf,summary=q))
    options=[e for e in entries if e["summary"]["false_starts"]<=old["false_starts"]]
    winner=min(options,key=lambda e:e["summary"]["censored_mean_ms"]) if options else None
    src=[q["id"] for q in rows]
    _write(MODEL,dict(protocol=_hash(data.PLAN),dev_ids=src,dev=entries,win=winner,standard=old,
                       dev_oracle=summary([evaluate(r,oracle(r)) for r in rows])))
    print("dev",old,"best",winner,flush=True)


def held():
    d=_read(data.OUT);p=_read(data.PLAN); m=_read(MODEL)
    if not d["complete"] or d["protocol"]!=_hash(data.PLAN) or m["protocol"]!=d["protocol"]:raise ValueError("Changed independent optical clock")
    rows=d["rows"][len(p["development"]):]; conf=m["win"]["config"]
    if {r["id"] for r in rows}&set(m["dev_ids"]):raise ValueError("Development and held releases overlap")
    value=dict(standard=[],segmented=[],augmented=[],known_separation_diagnostic=[])
    for r in rows:
        old=standard(r);value["standard"].append(evaluate(r,old))
        c=Cached(conf,prepare(r))
        new=[c.update(f["t"]*DT,f["raw"]) for f in r["frames"]]
        value["segmented"].append(evaluate(r,new))
        value["augmented"].append(evaluate(r,earlier_only(r,old,new)))
        value["known_separation_diagnostic"].append(evaluate(r,oracle(r)))
    roll={k:summary(v) for k,v in value.items()}
    _write(REPORT,dict(protocol=d["protocol"],source=_hash(data.OUT),model=_hash(MODEL),
                        settings=conf,held=value,summary=roll))
    print("held",roll,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("fit","held"))
    a=p.parse_args();fit() if a.mode=="fit" else held()
