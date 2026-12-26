"""CL1444. Grade the offline reader separately against simulated receipts."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import renew_stream as reader
from .pitch_stream import STEP

ROOT = Path("artifacts/cl1444_renew_stream")
SOURCE = ROOT.parent/"cl1442_renew_motion"
PANELS = ("cl1434", "cl1420")


def signature(data):
    """Simulated quantized displacements independent of host timestamp origin."""
    seq = [e for e in data["exchanges"] if e["sampled"] >= data["active"]]
    u0, q0 = [np.array(seq[0][k][1:4]) for k in ("ref","q")]
    x = [[round(1000*(e["sampled"]-data["active"]), 6),
          *np.rint(np.degrees(e["issued"][1:4]-u0)/STEP).tolist(),
          *np.rint(np.degrees(e["q"][1:4]-q0)/STEP).tolist()] for e in seq]
    return sha256(json.dumps(x).encode()).hexdigest()


def replay(session, data, repeated):
    try:
        return session.replay(data), False
    except ValueError as exc:
        if not repeated or str(exc) != "Repeated activation in this profile":
            raise
        # A separate read with learning disabled only in this grader.
        copy = reader.Session(session.arm.save(), learn=False,
                              renew=session.attempt is reader.Attempt)
        out = copy.replay(data)
        session.end = copy.end
        return out, True


def grade(r, streams):
    first = next((v["obs"]["now"] for v in r["trace"] if v["started"]), None)
    def by_time(a):
        return {round(t["ms"],4):t for t in a["proposals"]}
    online, fixed, frozen, masked = map(by_time, streams)
    assert online.keys() == frozen.keys() == fixed.keys()
    assert {k:v for k,v in online.items() if k<=200} == {k:v for k,v in masked.items() if k<=200}
    assert not masked or max(masked) <= 320
    info = dict(seed=r["seed"], offer=r["offer"], active=first is not None,
                excluded=streams[0].get("excluded",0), proposals=len(online), masked=len(masked),
                expired=streams[0].get("expired",False), keys=[], missing=[], extra=[])
    if first is None:
        assert all(t["state"] == "inactive" for t in streams) and not online
        return info
    info["body_error"] = max(abs(a-b) for a,b in zip(streams[0]["body"],r["local_body"],strict=True))
    origin = np.array(r["prefix"]["origin"][1:4])/STEP
    prior = origin
    decisions = set()
    for t in r["trace"]:
        issued = np.array(t["issued"][1:4])/STEP
        if t["choice"]:
            k = round(1000*(t["obs"]["now"]-first),4)
            decisions.add(k)
            log = t.get("renewed")
            late = log is not None
            if k not in online:
                info["missing"].append(dict(i=t["i"], late=late))
            else:
                p = online[k]
                assert p["issued"] == (issued-prior).tolist()
                def compare(q):
                    raw = prior+q["delta"]
                    assert max(abs(raw-origin))<=34 and max(abs(raw-prior))<=8
                    return np.clip(raw,-34,34)
                new, old, cold = map(compare,(p, fixed[k], frozen[k]))
                raw = prior+p["delta"]
                row = dict(i=t["i"], ms=k, late=late, renewed="renewed" in p,
                    same=bool((new==issued).all()), fixed=bool((old==issued).all()),
                    frozen=bool((cold==issued).all()), raw=bool((raw==issued).all()),
                    clipped=bool((raw!=new).any()), worst=int(max(abs(new-issued))),
                    changed=bool((old!=new).any()), max_step=int(max(abs(raw-prior))),
                    max_position=int(max(abs(raw-origin))))
                if late:
                    row["seen"] = log["seen"]
                    row["target_h"] = log["h"]
                    if row["renewed"]:
                        clock = p["renewed"]
                        row["clock_error"] = max(abs(clock[key]-log[key]) for key in ("p","h"))
                        row["count_ok"] = clock["seen"] == log["seen"] and clock["count"] == t["effect"]["n"]
                if not row["same"]:
                    row.update(predicted=new.tolist(), actual=issued.tolist(), forecast=p["h"],
                               expected=log["h"] if log else t["choice"]["originalH"], ratio=p["ratio"], used=t["choice"]["ratio"])
                info["keys"].append(row)
        prior = issued
    info["extra"] = sorted(online.keys()-decisions)
    return info


def describe(rows):
    decisions = [x for r in rows for x in r["keys"]]
    def summarize(group):
        return dict(n=len(group), **{k:sum(int(v[k]) for v in group)
                    for k in ("same","fixed","frozen","raw","clipped","renewed","changed")},
                    **{k:max((v[k] for v in group),default=0) for k in ("worst","max_step","max_position")})
    def first(key):
        return [next(x for x in r["keys"] if x[key]) for r in rows if any(x[key] for x in r["keys"])]
    clock = [v for v in decisions if "clock_error" in v]
    return dict(all=summarize(decisions), early=summarize([v for v in decisions if not v["late"]]),
        late=summarize([v for v in decisions if v["late"]]), first=summarize(first("late")),
        first_change=summarize(first("changed")), opening=summarize([v for r in rows if r["offer"]==0 for v in r["keys"]]),
        active=sum(r["active"] for r in rows), expired=sum(r["expired"] for r in rows),
        missing=sum(len(r["missing"]) for r in rows), extra=sum(len(r["extra"]) for r in rows),
        masked=sum(r["masked"] for r in rows), excluded=sum(r["excluded"] for r in rows),
        clock_wrong=sum(not x["count_ok"] or x["clock_error"]>1e-7 for x in clock),
        worst_clock=max((v["clock_error"] for v in clock),default=None),
        worst_body=max(r.get("body_error",0.) for r in rows),
        repeats=[r["seed"] for r in rows if r["repeated"]],
        skipped=[r["seed"] for r in rows if r["skipped"]])


def evaluate(path, convert):
    with gzip.open(path) as f:
        raw = json.load(f)
    sessions = [reader.Session(),reader.Session(renew=False),reader.Session(learn=False),reader.Session()]
    signatures, rows = {}, []
    for i,r in enumerate(raw):
        data = convert(r)
        token = signature(data) if data["active"] is not None else None
        repeated = token is not None and token in signatures
        prior = signatures.setdefault(token,r["seed"])
        before = sessions[0].arm.save()
        mask = deepcopy(data)
        if data["active"] is not None:
            for s,m in zip(mask["samples"],mask["marks"],strict=True):
                if s["sampled"] > mask["active"]+.20:
                    m[1] = None
        if i==4:
            restart = reader.Session(json.loads(json.dumps(sessions[0].arm.save())))
        outputs, skipped = zip(*(replay(s,d,repeated) for s,d in
                                 zip(sessions,(data,data,data,mask),strict=True)))
        if i>=4:
            assert replay(restart,data,repeated)==(outputs[0],skipped[0])
            assert restart.arm.save()==sessions[0].arm.save()
        assert sessions[0].arm.save()==sessions[1].arm.save()==sessions[3].arm.save()
        assert skipped[0] == skipped[1] == skipped[3]
        result = grade(r,outputs)
        if repeated:
            # Compare retaining this apparently distinct Ready history with
            # skipping the quantized repeat, as CL1442 does in simulation.
            after = sessions[0].arm.save()
            delta = np.subtract(after["mean"],before["mean"])
            body = delta.reshape(3,8)[:,:3].sum(1)
            remaining = [other["offer"] for other in raw[i+1:] if other["offer"]<8]
            result["duplicate"] = dict(prior=prior, remaining=remaining,
                updates=after["updates"]-before["updates"],extra=len(after["activations"])-len(before["activations"]),
                max_coefficient=float(abs(delta).max()),body_delta=body.tolist(),
                max_covariance=float(abs(np.subtract(after["P"],before["P"])).max()))
            print(result["duplicate"],flush=True)
        rows.append(dict(result, repeated=repeated, skipped=skipped[0]))
    return rows


def main():
    from . import ready_feedback_score as export
    from . import ready_return as base
    files = {ROOT/"PROTOCOL.md",Path(__file__),reader.previous.WEIGHTS,reader.arm.PRIOR,
             base.base.MODEL,base.POLICY}
    files.update(Path(__file__).with_name(name) for name in (
        "renew_stream.py","next_pitch.py","pitch_stream.py","arm_profile.py","cross_axis.py",
        "ready_feedback.py","ready_return.py","ready_feedback_score.py","ready_report_score.py",
        "paddle_future_score.py","renew_motion.cjs","impact_receipt.cjs","next_flight.cjs"))
    rows,stats = {},{}
    for panel in PANELS:
        group = rows[panel] = []
        for i in range(4):
            path = SOURCE/panel/f"vision/local/part-{i}.json.gz"
            files.add(path)
            group.extend(evaluate(path, export.convert))
        stats[panel] = describe(group)
        print(panel,stats[panel],flush=True)
    result = dict(rows=rows, stats=stats,
        pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in sorted(files)},
        cpu=process_time())
    print(result["cpu"])
    (ROOT/"results.json").write_text(json.dumps(result, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
