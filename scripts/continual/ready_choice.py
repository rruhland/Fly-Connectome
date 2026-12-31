"""CL1949. Before-release diagnostic. No device operations."""
import json
from pathlib import Path

import numpy as np

from . import ready_information_trial as probe, joint_sequence_score as prior
from .joint_sequence_score import pair, sessions, actor, films, fit
from .joint_sequence_fit import body, study

ROOT = Path("artifacts/cl1949_ready_choice")
RESULT = ROOT/"results.json.gz"
NAMES = ("ready","learned","fixed","negative")
REPEATS = 12


def assay(p,curve,tape,bank,noise):
    # First index is the pre-command encoder. Noisy phase is constant per setup.
    values = body.measured(p,tape,curve)[:,1:4]/study.TICK
    np.testing.assert_allclose(values[-1],tape[-1,1:4]*p[39:58:9],rtol=0.,atol=1.e-8)
    u = np.vstack([p[111:114],tape[:7,1:4]])
    y = np.floor(values[None,:8]+noise+.5)
    errors = [actor.lesson(u,z,bank) for z in y]
    return dict(issued=tape[:,1:4],measured=values,observed=y,error=errors,
                chose=[actor.decide(r) for r in errors],
                travel=np.linalg.norm(np.diff(values,axis=0),axis=1).sum()*study.TICK)


def measure(row,curve,wave,bank,patterns,prep):
    i = row["i"]
    s = row["rehearsal"]
    origin = np.array(s["params"])[110:115]
    p = np.array(s["params"])
    if curve is not None:
        p[31:58] = (body.normalize(curve)[0]*p[39:58:9,None]).ravel()
    if not wave:
        p[106] = 0.
    rng = np.random.default_rng(1949000+i//6)
    phase = rng.uniform(-.5,.5,(REPEATS,1,3))
    noise = np.random.default_rng(1949100+i).normal(0.,.12,(REPEATS,8,3))+phase
    z = p.copy()
    z[110:115] = 0.
    np.testing.assert_allclose(prep[-1],origin,rtol=0.,atol=1.e-8)
    out = dict(ready=assay(z,curve,prep,bank,noise))
    for name in NAMES[1:]:
        u = np.tile(origin,(24,1))
        u[:,1:4] += np.cumsum(patterns[name],0)
        assert abs(u).max()<=34 and abs(u[-1]-origin).max()==0
        out[name] = assay(p,curve,u,bank,noise)
    return out


def scenario(name,i):
    if not name.startswith("switch_"):
        return name
    return name[7:] if i%6 in (2,3,4) else "original"


def run(rows,tests,mode,repeat):
    n,main,hi,strong,seen,choice,rapid,speed,jerk,tail = [],[],[],[],[],[],[],[],[],[]
    for i,(r,a) in enumerate(zip(rows,tests,strict=True)):
        if i%6==0:
            last = 0
            first = a["learned"]["chose"][repeat]
        if mode in NAMES:
            j = a[mode]["chose"][repeat]
        elif mode=="first":
            j = first
        elif mode=="stale":
            j = tests[i-1 if i%6 in (2,5) else i]["learned"]["chose"][repeat]
        elif mode=="carry":
            j = last
        elif mode in ("broad","proposal"):
            j = int(mode=="proposal")
        elif mode=="reverse":
            j = 1-a["learned"]["chose"][repeat]
        else:
            raise ValueError(mode)
        v = r[("broad","proposal")[j]]
        last = v["cue"]
        n.append(v["n"])
        main.append(v["floor"])
        hi.append(v["high"])
        strong.append(v["strong"])
        seen.append(j==int(r["arm"]!="original"))
        choice.append(j)
        m = v["motion"]
        rapid.append([m[k]["rapid"] for k in ("issued","measured")])
        speed.append([m[k]["axes"]["arm"]["speed"] for k in ("issued","measured")])
        jerk.append([m[k]["axes"]["arm"]["jerk_per_speed"] for k in ("issued","measured")])
        tail.append(v["complete"])
    n = np.array(n)
    dist = np.array([[r[k]["n"] for r in rows] for k in ("broad","proposal")])
    return dict(n=n,slot=n.reshape(4,6).sum(0),count=n.sum(),high=sum(hi),floor=sum(main),strong=sum(strong),
                correct=sum(seen),choice=choice,lost=((n==0)&(dist>0)).sum(1),
                rapid=np.sum(rapid,0),speed=np.mean(speed,0),jerk=np.mean(jerk,0),tail=np.mean(tail))


def main():
    files = [Path(__file__),ROOT/"PROTOCOL.md",fit.RESULT,fit.MODEL,study.RESULT,
             fit.prior.steady.RESULT,probe.fit.FIT,*(Path(m.__file__) for m in
             (actor,probe,probe.fit,prior,body,study,fit,body.motion_alternative))]
    curves = pair.read(study.RESULT)["curves"]
    roster = pair.read(fit.prior.steady.RESULT)["rows"]
    records = pair.read(fit.RESULT)["rows"]
    bank = np.array(pair.read(fit.MODEL)["bank"])
    patterns = dict(zip(probe.ROLES,probe.motions(json.loads(probe.fit.FIT.read_text())),strict=True))
    evidence = {}
    for r in roster:
        path = fit.prior.steady.path(r["i"],"rehearsal",r["panel"])
        files.append(path)
        film, = pair.read(path)
        u = np.rint(np.array([t["issued"] for t in film["prefix"]["prep"]])/study.TICK)
        for key in records:
            name = key.removesuffix("_plain")
            z = np.array(curves[name]) if name!="original" else None
            a = measure(r,z,name==key,bank,patterns,u)
            evidence.setdefault(key,[]).append(a)
    stats = {}
    for wave in (True,False):
        for mode in ("original",*fit.teacher.ARMS,*["switch_"+v for v in fit.teacher.ARMS]):
            for panel in ("ordinary","soft"):
                row,a = [],[]
                for i in range(24):
                    arm = scenario(mode,i)
                    key = arm if wave else arm+"_plain"
                    slot = i*2+int(panel=="ordinary")
                    r = records[key][slot]
                    assert r["panel"]==panel and r["i"]==i
                    row.append(dict(r,arm=arm))
                    a.append(evidence[key][slot])
                label = mode+("_wave_" if wave else "_plain_")+panel
                stats[label] = {k:[run(row,a,k,j) for j in range(REPEATS)]
                                for k in (*NAMES,"first","stale","carry","broad","proposal","reverse")}
    sessions.base.write(RESULT,dict(report=stats,evidence=evidence,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
