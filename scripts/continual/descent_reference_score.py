"""CL1998. Compare recorded online estimates against private simulation labels."""
from dataclasses import replace
from math import asin
import json
from types import SimpleNamespace
from time import process_time

import numpy as np

from . import descent_reference as sensor, resting_pitch
from .descent_reference_pixels import Sample
from .descent_reference_panel import N,PROFILES,ROOT,load
from .ready_orientation import Reading,MISSING

STEPS = (1,2,4,8)


def q(a):
    return np.percentile(a,[0,50,95,100]).tolist() if len(a) else None


def score(items):
    if not items:
        return dict(n=0)
    target = np.rad2deg([t for t,v in items])
    predicted = np.rad2deg([v.tilt if v and v.present else 0. for t,v in items])
    seen = np.array([bool(v and v.present) for t,v in items])
    unc = np.rad2deg([v.sigma if v else 0. for t,v in items])
    a = np.abs(predicted-target)
    err = a[seen]
    n = lambda mask:int(np.sum(mask))
    avg = lambda x:float(np.mean(x)) if len(x) else None
    return dict(n=len(a),seen=n(seen),mae=avg(a),absolute=q(a),measured=avg(err),
                rms=float(np.sqrt(np.mean(a**2))),bias=avg(predicted-target),
                above_one=n(a>1.),above_two=n(a>2.),zeros=n(target==0.),
                false_two=n((a>2.)&(target==0.)),wrong_sign=n(predicted*target<0),
                uncertainty=q(unc[seen]),within_one_sigma=n(seen&(a<=unc)),
                within_two_sigma=n(seen&(a<=2.*unc)))


def rows(r,stress=None):
    rng = np.random.default_rng(199875+100*r["index"]+r["step"])
    for i,data in enumerate(r["frames"]):
        p = Sample(**data)
        if stress=="jitter":
            p = replace(p,stamp=p.stamp-rng.uniform(0.,.012))
        elif stress=="noise":
            dx,dy = rng.normal(0.,1.5,2)
            def shift(mark):
                return (mark[0]+dx,mark[1]+dy,mark[2]) if mark else None
            p = replace(p,raw=shift(p.raw),spot=shift(p.spot))
        elif stress=="missing" and i%4==3:
            p = replace(p,raw=None,spot=None)
        yield p


def simple(samples,center):
    # CL1724 needs a currently visible face field. Use the held ellipse center
    # throughout these passive clips. CL1724 excludes missing side samples.
    d = [dict(gate=dict(read=p.read,stamp=p.stamp),ball=p.raw,face=center) for p in samples]
    old = resting_pitch.gravity(d)
    return sensor.Axis(np.deg2rad(-old),.015) if old is not None else None


def clip(r,samples):
    mark = SimpleNamespace(center=r["center"],normal=r["normal"]) if r["center"] else None
    return SimpleNamespace(mark=mark,rows=samples)


def measurement(r,stress=None):
    samples = list(rows(r,stress))
    center,normal = r["center"],r["normal"]
    axes,speeds = {},{}
    cue = r["cue"]
    hit = r["hits"][0] if r["hits"] else None
    for mode in ("raw","flat","project","area"):
        fall,arc,ok,disp = sensor.observed(samples,center,normal,mode)
        axes[mode] = sensor.lesson(fall,arc,ok)
        if mode=="area":
            axes["fall"] = sensor.lesson(fall,arc,ok,False)
            axes["rebound"] = sensor.lesson(None,arc,ok)
            axes["line"] = disp if ok else None
        if mode in ("area","raw"):
            for name,cut in (("cue",cue),("deadline",hit)):
                if cut is None:
                    early = []
                elif name=="cue":
                    early = [p for p in samples if p.read<=cut]
                else:
                    early = [p for p in samples if p.read<cut]
                first = sensor.observed(early,center,normal,mode)[0]
                axes[name+"_"+mode] = first and first.axis
                if name=="cue" and mode=="area":
                    speeds["cue"] = first
        speeds[mode] = fall
    axes["legacy"] = simple(samples,center)
    return samples,axes,speeds


def unique(records):
    assert len(records)==8*N
    assert len({(v["index"],v["step"]) for v in records})==len(records)
    for i in range(N):
        block = sorted((r for r in records if r["index"]==i),key=lambda r:r["step"])
        assert [r["step"] for r in block]==list(range(8))
        yield block


def collect(records,stress=None):
    groups = list(unique(records))
    result = []
    for i,block in enumerate(groups):
        history = sensor.Memory()
        frozen,counts = None,0
        previous = []
        for j,r in enumerate(block):
            norm = r["normal"]
            samples,axes,speeds = measurement(r,stress)
            item = clip(r,[])
            pred = history.begin(item)
            assert pred==sensor.tilt(norm,sensor.combine(history.axes))
            partial = sensor.combine([*history.axes,axes["cue_area"]]) if r["cue"] else None
            estimates = dict(prior=pred,latched=sensor.tilt(norm,partial),
                             zero=Reading(0.,0.,True),
                             level=Reading(asin(norm[0]),.007,True) if norm else MISSING,
                             edges=Reading(**r["prior"]),frozen=sensor.tilt(norm,frozen))
            item.rows = samples
            lesson = history.finish()
            assert lesson==axes["area"]
            if lesson:
                counts += 1
                frozen = frozen or lesson
            axes["pooled"] = sensor.combine(history.axes)
            estimates.update({k:sensor.tilt(norm,v) for k,v in axes.items()})
            result.append(dict(r=r,angles=estimates,axes=axes,speeds=speeds,count=counts,
                               used=lesson is not None))
            previous.append(lesson)
    return result


def angles(records,names):
    return {name:score([(x["r"]["tilt"],x["angles"][name]) for x in records]) for name in names}


def rolls(records,names):
    def roll(v):
        return Reading(v.roll,v.sigma,True) if v else MISSING
    return {name:score([(x["r"]["roll"],roll(x["axes"][name])) for x in records]) for name in names}


def history(records):
    result = {}
    for n in STEPS:
        chosen = [x for x in records if x["r"]["step"]+1==n]
        supported = [x for x in records if x["count"]==n and x["used"]]
        result[n] = dict(offers=angles(chosen,("area","prior","pooled")),
                         supported=q([x["count"] for x in chosen]),
                         roll=rolls(chosen,("area","pooled")),
                         measured=angles(supported,("pooled",)),measured_roll=rolls(supported,("pooled",)))
    return result


def speeds(records):
    def numeric(items):
        good = [(a,b) for a,b in items if b is not None]
        total = [abs(a-(b if b is not None else 0.)) for a,b in items]
        if not good:
            return dict(n=len(items),seen=0,mae=float(np.mean(total)))
        a,b = np.array(good).T
        return dict(n=len(items),seen=len(good),mae=float(np.mean(total)),
                    measured=float(np.mean(abs(a-b))),bias=float(np.mean(b-a)),
                    error=q(abs(a-b)),nonzero=int(np.sum(abs(a)>0.)),
                    correct=int(np.sum(a*b>0)))
    output = {}
    for mode in ("cue","raw","flat","project","area"):
        x,y = [],[]
        for e in records:
            value = e["speeds"][mode]
            true = np.array(e["r"]["initial"])[3:5]*1e3
            x.append((true[0],1e3*value.depth if value and value.depth is not None else None))
            y.append((true[1],1e3*value.lateral(value.axis) if value else None))
        output[mode] = dict(depth=numeric(x),lateral=numeric(y))
    return output


def changes(records):
    speakers = {v["r"]["index"]:v for v in records if v["r"]["step"]==7}
    prior,guard = [],[]
    for v in records:
        if v["r"]["step"]!=0:
            continue
        r = v["r"]
        earlier = speakers[(r["index"]+6)%N]
        old = sensor.tilt(r["normal"],earlier["axes"]["pooled"])
        reset = sensor.shifted(earlier["r"]["center"],r["center"])
        prior.append((r["tilt"],old))
        guard.append((r["tilt"],MISSING if reset else old))
    return dict(stale=score(prior),checked=score(guard),
                reset=score([(a,MISSING) for a,b in prior]))


def run(records,stress=None):
    results = collect(records,stress)
    names = list(results[0]["angles"])
    if stress:
        names = ["prior","cue_area","fall","area","pooled"]
    test = lambda f:[v for v in results if f(v["r"])]
    data = dict(all=angles(results,names),
                prior=angles(test(lambda r:r["step"]>0),("prior","frozen","area","latched")),
                history=history(results))
    if stress:
        return data
    data["velocities"] = speeds(results)
    data["shift"] = changes(results)
    data["rolls"] = rolls(results,list(results[0]["axes"]))
    for style in ("office","texture"):
        data[style] = angles(test(lambda r:r["style"]==style),("edges","level","prior","area","pooled"))
    data["first"] = angles(test(lambda r:r["step"]==0),
                           ("edges","level","prior","cue_area","deadline_area","area"))
    data["timing"] = dict(
        attempts=len(results),
        hits=sum(bool(r["hits"]) for r in records),
        public=sum(r["cue"] is not None for r in records),
        strict=sum(r["strict"] is not None for r in records),
        late=sum(int(r["cue"]>=r["hits"][0]) for r in records if r["cue"] and r["hits"]),
        lead_ms=q([1000.*(r["hits"][0]-r["cue"]) for r in records if r["cue"] and r["hits"]]),
        early_estimates=sum(bool(x["axes"]["cue_area"] and x["r"]["hits"] and
                                 x["r"]["cue"]<x["r"]["hits"][0]) for x in results),
        optical_ms=q([v for r in records for v in r["ms"]]),
        absent=sum(x["r"]["normal"] is None for x in results))
    return data


def compare_velocity(a,b):
    out = {}
    for mode in ("raw","project","area"):
        errors = []
        for x,y in zip(a,b):
            assert x["seed"]==y["seed"] and x["initial"][4]==y["initial"][4]
            def estimate(r):
                v = sensor.observed(list(rows(r)),r["center"],r["normal"],mode)[0]
                return None if not v else 1e3*v.lateral(v.axis)
            p,q0 = estimate(x),estimate(y)
            if p is not None and q0 is not None:
                errors.append(abs(q0-p))
        out[mode] = dict(n=len(a),paired=len(errors),difference=q(errors),
                         mae=float(np.mean(errors)) if errors else None)
    return out


def controls(records):
    out = {}
    for name in ("still","carry","line"):
        group = [r for r in records if r["profile"]==name]
        assert len(group)==N
        seen = [measurement(r)[1] for r in group]
        out[name] = dict(n=len(seen),cues=sum(r["cue"] is not None for r in group),
                         early=sum(v["cue_area"] is not None for v in seen),
                         updates=sum(v["area"] is not None for v in seen))
    return out


def report():
    begin = process_time()
    measurements = {name:load(name) for name in (*PROFILES,"pilot","negative")}
    cpu = {k:v["cpu"] for k,v in measurements.items()}
    data = {k:v["rows"] for k,v in measurements.items()}
    main = {k:run(data[k]) for k in PROFILES}
    stress = {k:run(data["depth"],k) for k in ("noise","missing","jitter")}
    velocity = compare_velocity(data["lateral"],data["depth"])
    negative = controls(data["negative"])
    cpu["report"] = process_time()-begin
    return dict(main=main,stress=stress,matching=velocity,controls=negative,
                cost=cpu,cpu=sum(cpu.values()))


if __name__=="__main__":
    scores = report()
    with (ROOT/"summary.json").open("x") as f:
        json.dump(scores,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
    print(scores["cost"],scores["controls"])
