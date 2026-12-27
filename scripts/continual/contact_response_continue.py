"""CL1921. Known-policy forecast under the identical prefix and decision rule."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

from . import contact_response_rates as motion, contact_response_score as prior
from .contact_response_score import ROOT, ROLES, LAWS, io, pair, test, films, actor, history, rebound_curve

PLAN = ROOT/"CONTINUE.md"
LOCK = "4cb18ff86ffda3134f09be7869e9d65e58200e0051d9344e9156bc091bed43aa"
RESULT = ROOT/"continuation.json.gz"
SUMMARY = ROOT/"continuation_summary.json"


def predictions(rows,data,key,role,weights,offset):
    out = []
    for r in rows:
        i = r["i"]
        if i%6==0:
            model = motion.Memory()
        sample = data[key,i,role]
        decision,internal = model.estimate(sample.prefix,sample.ready,offset,role,weights)
        model.update(sample.complete,decision)
        item = dict(i=i,usable=r["usable"],decision=decision)
        if r["usable"]:
            assert abs(decision["speeds"]["hold"]-r["forecast"]["speeds"]["carry"])<1.e-9
            s = sample.prefix
            body,face,forecast = internal
            # Only in grading, see what an exact future continuation would imply.
            u = sample.complete.u
            np.testing.assert_array_equal(u[:len(s.u)],s.u)
            future = u[len(s.u):len(s.u)+len(forecast)]
            at = decision["times"]["adjusted"]
            realized = motion.predict(s,at,body,face,future)
            speed = dict(decision["speeds"],future=realized)
            truth = 1000.*r["contact"][0]
            item.update(speed=speed,truth=truth,error={k:v-truth for k,v in speed.items()},
                        command_error=forecast-future)
        out.append(item)
    return out


def stats(rows):
    active = [r for r in rows if r["usable"]]
    values = {}
    for name, subset in (("first",[r for r in active if r["i"]%6==0]),
                         ("later",[r for r in active if r["i"]%6]),
                         ("switch",[r for r in active if r["i"]%6 in (3,4)]),
                         ("restore",[r for r in active if r["i"]%6==5])):
        keys = (*motion.RULES,"future")
        err = abs(np.array([[r["error"][k] for k in keys] for r in subset]))
        group = np.array([r["i"]//6 for r in subset])
        gain = err-err[:,keys.index("policy"),None]
        omit = [gain[group!=j].mean(0) for j in range(4)]
        values[name] = dict(n=len(err),mae=dict(zip(keys,err.mean(0),strict=True)),
                            threshold={k:sum((r["truth"]>50.)!=(r["speed"][k]>50.) for r in subset)
                                       for k in keys},
                            cmd_mae=np.abs([r["command_error"] for r in subset]).mean((0,2)),
                            omit_gain=dict(zip(keys,np.min(omit,axis=0),strict=True)))
    return values


def choose(data,records,sequence,rule,offset,weights):
    trace = []
    for i,key in enumerate(sequence):
        if i%6==0:
            memory,material = motion.Memory(),rebound_curve.Memory()
        sample = data[key,i,"rehearsal"]
        estimate = material.predict()["carry"]
        proposal,_ = memory.estimate(sample.prefix,sample.ready,offset,"mixed",weights)
        mixed = actor.decide(rule,proposal,estimate)
        role = ROLES[int(mixed)]
        chosen = data[key,i,role]
        current = proposal if mixed else memory.estimate(sample.prefix,sample.ready,offset,role,weights)[0]
        material.update(chosen.lesson)
        memory.update(chosen.complete,current)
        rec = records[key,i][role]
        trace.append(dict(i=i,j=int(mixed),proposal=proposal,estimate=estimate,n=rec["n"],floor=rec["floor"]))
    return trace


def main():
    assert sha256(PLAN.read_bytes()).hexdigest()==LOCK
    previous = pair.read(prior.RESULT)
    assert films.src.pins(list(map(Path,previous["pins"])))==previous["pins"]
    files = [PLAN,prior.RESULT,prior.OFFSET,history.REPORT,test.MODEL,Path(__file__),
             *(Path(m.__file__) for m in (prior,actor,motion,motion.phase_motor,motion.mixed)),
             *test.inputs()]
    data,records,holds = prior.load(files)
    assert holds==previous["holds"]
    offset = json.loads(prior.OFFSET.read_bytes())["mean"]
    weights = dict(rehearsal=np.array(test.old.policy("rehearsal")["phaseWeights"]),mixed=np.array(test.weights()))
    evidence = {}
    for name,rows in previous["evidence"].items():
        key,role = name.split("_")
        evidence[name] = predictions(rows,data,key,role,weights,offset)
    original = pair.read(history.REPORT)
    traces,control = {},{}
    for k in history.SERIES:
        sequence = original["paths"][k]["laws"]
        offers = [records[key,i] for i,key in enumerate(sequence)]
        runs = {r:choose(data,records,sequence,r,offset,weights) for r in motion.RULES}
        base = previous["traces"][k]["material"]
        assert [r["j"] for r in runs["hold"]]==[r["j"] for r in previous["traces"][k]["carry"]]
        traces[k] = runs
        control[k] = {r:prior.grade(offers,path,base) for r,path in runs.items()}
    io.save(RESULT,dict(evidence=evidence,traces=traces,pins=films.src.pins(files)))
    io.save(SUMMARY,dict(evidence={k:stats(v) for k,v in evidence.items()},control=control))
    print("CPU",pair.cpu())


if __name__=="__main__":
    main()
