"""CL1450. Audit offline record identity and simulated repeated movements."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import resource

import numpy as np

from . import receipt_identity as adapter
from .receipt_identity import arm, reader, movement, tape_of, evidence
from .ready_feedback import STEP

ROOT = Path("artifacts/cl1450_receipt_identity")
SOURCES = (1399,1410,1414,1418,1419,1420,1421,1434,1442)
PRIMARY = ROOT.parent/"cl1442_renew_motion"


def shifted(record):
    """Translate the host clock by a day without changing measured angles."""
    def later(row):
        return {k:v+86400 if k in ("sampled","stamp") else v for k,v in row.items()}
    return dict(record, active=record["active"]+86400,
                exchanges=[later(e) for e in record["exchanges"]],
                samples=[later(s) for s in record["samples"]],
                onset=dict(wrist=[[a+86400 for a in t] if t else None
                                  for t in record["onset"]["wrist"]]))


def altered(tape, *, milliseconds=0., counts=0.):
    ms,u,q = tape[-1]
    return [*tape[:-1],(ms+milliseconds,(u[0]+counts*STEP,*u[1:]),q)]


def checks(tape, other):
    key = movement(tape)
    return dict(rebased=key==movement(other), exact=arm.fingerprint(tape)==arm.fingerprint(other),
                count=key!=movement(altered(tape,counts=1.)),
                ms=key!=movement(altered(tape,milliseconds=1.)))


def actual_tape(raw):
    # Independent grader. Reconstruct CL1442's offsets in native degrees
    # using the actor trace only after the public reader has run.
    rows = [s for s in raw["trace"] if s["started"]]
    start = rows[0]["obs"]["now"]
    origin = raw["prefix"]["origin"][1:4]
    q0 = rows[0]["encoder"]
    return [(1000*(s["obs"]["now"]-start), tuple(np.subtract(s["issued"][1:4],origin)),
             tuple(np.subtract(s["encoder"],q0))) for s in rows]


def quantized(tape):
    assert all(abs(ms-j*1000/30)<1e-6 for j,(ms,_,_) in enumerate(tape))
    values = np.array([[*u,*q] for _,u,q in tape])/STEP
    assert np.max(abs(np.rint(values)-values))<1e-8
    return tuple(np.rint(values).astype(int).ravel().tolist())


def measure(arm_state, other):
    w, p = arm_state.model.w-other.model.w, arm_state.model.p-other.model.p
    return dict(weights=float(np.max(abs(w))), covariance=float(np.max(abs(p))),
                body=float(np.max(abs(w.reshape(3,8)[:,:3].sum(1)))),
                updates=arm_state.updates-other.updates)


def probe(profile, tape):
    # Explicitly evaluate the next public tape without updating the fitted model.
    return np.array([x["prediction"] for x in profile.follow(tape,learn=False)])


def parity(records, future):
    online, original, matched = adapter.Session(), reader.Session(), arm.Profile()
    detail = []
    biggest = 0.
    for i,(raw,data) in enumerate(records):
        if i==4:
            restart = adapter.Session(json.loads(json.dumps(online.save())))
        result = online.replay(data)
        if i>=4:
            assert restart.replay(data)==result and restart.save()==online.save()
        reference = original.replay(data)
        assert reference=={k:v for k,v in result.items() if k!="lesson"}
        if data["active"] is None:
            assert result["lesson"]=="inactive"
            continue
        t = actual_tape(raw)
        biggest = max(biggest,float(np.max(abs(np.subtract(result["body"],raw["local_body"])))))
        seen = arm.fingerprint(t) in matched.past
        if not seen:
            matched.follow(t)
        assert seen==(result["lesson"]=="repeated movement")
        detail.append(dict(seed=raw["seed"],lesson=result["lesson"],proposals=len(result["proposals"])))
    restored = adapter.Session(json.loads(json.dumps(online.save())))
    assert restored.save()==online.save()
    other = tape_of(future)
    pred = probe(matched,other)
    result = dict(rows=detail, records=len(online.records),learned=len(online.motions),body_error=biggest)
    for key,profile in (("adapter",restored.arm),("legacy",original.arm)):
        result[key] = dict(**measure(profile,matched), prediction=float(np.max(abs(probe(profile,other)-pred))))
    return result


def audit(records, name, group, totals, pairs, registry):
    observed = {}
    for raw,data in records:
        if data["active"] is None:
            totals["inactive"]+=1
            continue
        t = tape_of(data)
        motion = movement(t)
        key = evidence(data,motion)
        rebase = shifted(data)
        totals.update(checks(t,tape_of(rebase)))
        totals["active"]+=1
        totals["evidence"]+=int(key==evidence(rebase,motion))
        identity = dict(condition=name,room=group,seed=raw["seed"])
        truth = quantized(actual_tape(raw))
        if motion in observed:
            prior,past,old_key = observed[motion]
            pairs.append(dict(prior=prior["seed"], **identity, same_evidence=old_key==key,
                same_tape=arm.fingerprint(t)==arm.fingerprint(past),
                max_elapsed_ms=max(abs(x[0]-y[0]) for x,y in zip(t,past,strict=True))))
        observed[motion]=(identity,t,key)
        registry.append((motion,key,truth,identity))


def collisions(registry):
    by_motion = defaultdict(list)
    by_truth = defaultdict(set)
    for motion,key,truth,identity in registry:
        by_motion[motion].append((key,truth,identity))
        by_truth[truth].add(motion)
    repeated = [g for g in by_motion.values() if len(g)>1]
    return dict(unique=len(by_motion), repeated_groups=len(repeated),
        merged=sum(len({t for _,t,_ in g})>1 for g in repeated),
        split=sum(len(m)>1 for m in by_truth.values()),
        distinct_seeds=sum(len({i["seed"] for _,_,i in g})>1 for g in repeated),
        distinct_records=sum(len({k for k,_,_ in g})>1 for g in repeated),
        records=len({k for _,k,_,_ in registry}))


def desk():
    raw = arm.logs.recorded()
    counts = Counter()
    motions = []
    for _, tape in arm.logs.read(StringIO(raw)):
        rebase = [(((ms/1000+86400)-86400)*1000,u,q) for ms,u,q in tape]
        counts.update(checks(tape,rebase))
        motions.append(movement(tape))
    return dict(counts=counts,unique=len(set(motions)), n=len(motions), source=arm.logs.SOURCE,
                digest=sha256(raw.encode()).hexdigest())


def main():
    from . import ready_feedback_score as export, ready_return as base
    files = {Path(__file__),ROOT/"PROTOCOL.md",arm.PRIOR,base.POLICY,base.base.MODEL,reader.previous.WEIGHTS}
    files.update(Path(__file__).with_name(k+".py") for k in (
        "arm_profile","hold_forecast","cross_axis","receipt_identity","renew_stream","next_pitch",
        "pitch_stream","ready_feedback","ready_return","ready_feedback_score","ready_report_score",
        "paddle_future_score","renew_motion"))
    totals, pairs, registry = Counter(), [], []
    sessions = {}
    for n in SOURCES:
        for path in sorted(ROOT.parent.glob(f"cl{n}_*/**/local/part-?.json.gz")):
            files.add(path)
            group = int(path.name[5])
            with gzip.open(path) as f:
                records = [(r,export.convert(r)) for r in json.load(f)]
            if n==1442 and path.parent.parent.name=="vision":
                future = ROOT.parent/f"cl1419_untouched/vision/local/part-{group}.json.gz"
                with gzip.open(future) as f:
                    later = next(v for v in map(export.convert,json.load(f)) if v["active"] is not None)
                sessions[str(path)] = parity(records,later)
            audit(records,str(path.parent.parent),group,totals,pairs,registry)
            totals["sessions"]+=1
    assert len(sessions)==8
    d = dict(sessions=sessions,counts=totals,pairs=pairs,collisions=collisions(registry),desk=desk(),
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in sorted(files)})
    d["cpu"] = sum(r.ru_utime+r.ru_stime for r in map(resource.getrusage,
                                                        (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)))
    print({k:v for k,v in d.items() if k not in ("pins","sessions")},flush=True)
    for k,v in sessions.items():
        print(k,v["learned"],v["adapter"],v["legacy"])
    (ROOT/"results.json").write_text(json.dumps(d,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
