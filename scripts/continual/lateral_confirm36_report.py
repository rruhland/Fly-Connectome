"""CL2036. Independent history, exposure and trajectory verification."""
from hashlib import sha256
import json
import sys
from time import process_time
import numpy as np

from . import lateral_confirm36 as study
from . import pitch_field_report as old
from . import small_retain_report as matched
from .lateral_confirm36 import MODES,ANGLES,BODIES,N,ROOT,archive,field,live,motor


def verify(stored):
    assert stored["lock"]==sha256(study.LOCK.read_bytes()).hexdigest()
    assert stored["seed"]==study.SEED and tuple(stored["histories"])==MODES
    games = stored["histories"]
    for k,rows in games.items():
        assert len(rows)==8*N
        agents = [live.prior.player("curve") for _ in range(N)]
        memories = [motor.Memory(motor.CANDIDATES["drift"]) for _ in range(N)]
        for j in range(8):
            group = rows[j*N:(j+1)*N]
            for i,r in enumerate(group):
                assert r["i"]==i and r["j"]==j
                assert r["before"]==agents[i].save()
                state = agents[i].estimate().values()
                assert r["state"]==state.tolist()
                m = memories[i]
                assert r["count"]==m.count and r["memory"]==m.value
                np.testing.assert_array_equal(r["offset"],m.adjustment(state))
                prev = games["stock"][j*N+i]
                assert prev["start"]==r["start"] and prev["registered"]==r["registered"]
                if not j:
                    assert all(prev[l]==r[l] for l in ("command","hits","before","reading","signal"))
                u = np.asarray(r["command"])
                rate = np.diff(u,axis=0,prepend=0.)
                active = slice(r["start"],r["end"])
                assert not u[:,[0,4]].any() and abs(u).max()<=34 and abs(rate).max()<=8
                assert not (abs(np.diff(rate,axis=0,prepend=0.)[active])>4).any()
                assert not rate[:r["start"]].any() and not rate[r["end"]:].any()
                reading = live.records.practice.read_public(r)
                signal = motor.evidence(r["sample"],reading)
                assert json.loads(json.dumps(signal))==r["signal"]
                for key,height in (("combined",.045),("combined50",.050)):
                    h = r["hits"][:len(r["clearance"])]
                    assert field.score.streak(h,r["clearance"],height)==r[key]
            copied = [dict(item) for item in group]
            study.update(k,copied,agents,memories)
            assert copied==group
            if k=="wrong":
                assert all(r["source"]!=r["i"] for r in group)
                assert sorted(r["source"] for r in group if r["source"] is not None)==[
                    i for i,r in enumerate(group) if r["source"] is not None]


def audit(rows):
    """Coverage and side-speed accuracy. Do not condition primary scores on this subset."""
    s = [r for r in rows if r["signal"] is not None]
    tests = [r for r in s if r["audit_signal"] is not None]
    out = dict(n=len(rows),registered=sum(r["registered"] for r in rows),
               active=sum(r["active"] for r in rows),late=sum(r["late"] for r in rows),
               angle=sum(r["angle"] is not None for r in rows),
               exposures=sum(r["frames"] for r in rows),ball=sum(r["side"] for r in rows),
               retained=sum(len(r["sample"]) for r in rows),accepted=sum(r["reading"] is not None for r in rows),
               signal=len(s),audited=len(tests),one=sum(r["count"]>0 for r in rows),
               two=sum(r["count"]>=2 for r in rows),used=sum(any(r["offset"]) for r in rows),
               updates=sum(r["count"]!=r["updates"] for r in rows))
    if len(tests)>1:
        data = np.array([r["audit_signal"] for r in tests])
        side = np.asarray([[r["signal"][k][0] for k in ("before","after")] for r in tests])
        actual = data[:,2]-data[:,1]
        estimate = side[:,1]-side[:,0]
        out.update(correlation=np.corrcoef(estimate,actual)[0,1],sign=(actual*estimate>0).sum(),
                   abs_error=np.median(abs(estimate-actual)),delay_ms=np.quantile(data[:,0]*1000.,[.1,.5,.9]))
    return out


def score(rows):
    data = old.grade(rows,True)
    data["evidence"] = audit(rows)
    held = [r["held_mm"] for r in rows if r["held_mm"] is not None]
    data["hold_mm"] = [np.mean(held),np.max(held)] if held else None
    return data


def effects(a,b):
    result = old.compare(a,b)
    for key in old.METRICS:
        totals = [np.array([x[key] for x in v]).reshape(-1,N).T for v in (a,b)]
        for threshold in (1,2,3,4,8):
            x,y = (v>=threshold for v in totals)
            delta = x.astype(int)-y
            effect = matched.aggregate(delta,np.arange(N),threshold in (2,3))
            result[key][str(threshold)] = {k:v for k,v in effect.items() if k!="per_history"}
    return result


def panel(name,body):
    stored = archive.load(ROOT/f"{name}-{body}.json.gz")
    assert stored["angle"]==name and stored["body"]==body
    verify(stored)
    games = stored["histories"]
    later = {k:v[N:] for k,v in games.items()}
    labels = field.delivery.GROUPS
    true = [field.room(i+study.SHIFT,body) for i in range(N)]
    err = [r["angle"]-true[r["i"]][r["j"],108] for r in games["drift"] if r["angle"] is not None]
    angle = np.quantile(np.rad2deg(abs(np.array(err))),[.1,.5,.9]) if err else None
    data = dict(name=name,body=body,cpu=stored["cpu"],calls=stored["calls"],angle_error=angle,
                scores={k:score(v) for k,v in later.items()},
                complete={k:audit(v) for k,v in games.items()},
                changes={k:effects(later["drift"],v) for k,v in later.items() if k!="drift"},
                second=old.compare(later["drift"][:N],later["stock"][:N])["movement"],
                intervals={t:{k:old.grade([r for r in v if r["j"] in indices]) for k,v in games.items()}
                           for t,indices in old.PHASES.items()},
                contact={group:{k:old.grade([r for r in v if labels[r["i"]%4]==group])
                                for k,v in later.items()} for group in labels})
    print(name,body,*(data["scores"][k]["combined"] for k in MODES),flush=True)
    return data


def transfer(panels):
    same = panels["same"]
    drift = same["scores"]["drift"]
    stock = same["scores"]["stock"]
    effect = same["changes"]["stock"]
    criteria = dict(robust=effect["combined"]["3"]["omit_best"]>0,
                    height=effect["combined50"]["3"]["net"]>0,
                    open45=effect["combined"]["1"]["net"]>=0,
                    timing=all(panels[v]["changes"]["stock"]["combined"]["3"]["net"]>=0
                               for v in ("early","late")),
                    motion=all(drift["measured"][i]<=1.05*stock["measured"][i] for i in (2,3)))
    learning = {k:same["changes"][k]["combined"]["3"]["omit_best"]>0 for k in ("wrong","frozen")}
    return dict(criteria=criteria,transfer=all(criteria.values()),learning=learning,
                context=all(learning.values()),repeated=same["changes"]["once"]["combined"]["3"]["net"]>0)


def run(name):
    start = process_time()
    if name not in ANGLES or study.pins()!=study.LOCK.read_text():
        raise ValueError("Invalid study")
    panels = {body:panel(name,body) for body in BODIES}
    archive.save(ROOT/f"{name}-report.json.gz",dict(panels=panels,decision=transfer(panels),cpu=process_time()-start))


def summary():
    report = dict(study="CL2036",columns=["total","one","pair","triple","four","eight"],panels={},
                  decisions={},seconds={},calls={})
    for name in ANGLES:
        raw = archive.load(ROOT/f"{name}-report.json.gz")
        report["decisions"][name] = raw["decision"]
        report["seconds"][name+"-report"] = raw["cpu"]
        report["panels"][name] = {}
        for body,r in raw["panels"].items():
            report["seconds"][name+"-"+body] = r["cpu"]
            report["calls"][name+"-"+body] = r["calls"]
            outcomes = {k:{m:a[m] for m in (*old.METRICS,"n","active","measured","issued","hold_mm")}
                        for k,a in r["scores"].items()}
            report["panels"][name][body] = dict(scores=outcomes,coverage=r["complete"]["drift"],
                angle_error=r["angle_error"],second=r["second"],timing=r["changes"]["stock"]["movement"],
                contrasts={k:{m:dict(v[m]["3"],gained=v[m]["gained"][2],lost=v[m]["lost"][2])
                              for m in ("combined","combined50")} for k,v in r["changes"].items()})
    report["cpu"] = sum(report["seconds"].values())
    with (ROOT/"summary.json").open("x") as out:
        json.dump(report,out,indent=2,allow_nan=False,default=lambda x:x.tolist())
        out.write("\n")


if __name__=="__main__":
    for arg in sys.argv[1:]:
        summary() if arg=="summary" else run(arg)
