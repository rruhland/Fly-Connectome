"""CL1768. Offline optical and collision grading of forecasts from fixed records."""
import argparse
from contextlib import contextmanager
import gzip
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import resource
from statistics import mean, median
from unittest.mock import patch

import numpy as np

from . import desk_sideways as model, desk_pace, drift_evidence_score as input_data
from . import sliding_impact as fork, strike_lookup as study

ROOT = Path("artifacts/cl1768_desk_sideways")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "e28350088cf3344d0c9a2bbd9f178e773b875139712211181694f13ffecf0ae9"
DEADLINES = (67., 100., 133., 200.)
CUES = (*model.STAGES, "select")


def cpu():
    return sum(r.ru_utime+r.ru_stime for r in
               map(resource.getrusage, (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)))


@contextmanager
def signed():
    """Keep physics intact. Replace the unused lift return channel by signed lateral offset."""
    code = fork.source()
    assert code.count("hit[0]=lift;") == 1
    edited = code.replace("hit[0]=lift;", "hit[0]=off[1];")
    with patch.object(fork, "source", return_value=edited), fork.runtime() as evaluate:
        yield evaluate


def contact(evaluate, f, r):
    result = evaluate(f["params"], [f["tape"]])[0]
    impacts = result[result[:, 3] > 0]
    np.testing.assert_allclose(impacts[:, 1:], np.array(f["expected"]).reshape(-1,5)[:, 1:],
                               rtol=0., atol=1.e-7, err_msg=str(f["seed"]))
    assert np.all(abs(impacts[:, 0]) <= impacts[:, 2]+1.e-9)
    if len(impacts) < 2:
        return None
    off, _, radius, at, _ = impacts[1]
    np.testing.assert_allclose([at, radius], [r["contacts"][1][k] for k in ("time", "radius")],
                               rtol=0., atol=1.e-7)
    origin = next((d["gate"]["read"] for d in r["detections"] if d["gate"]["verified"]), None)
    active = next((v["obs"]["now"] for v in r["trace"] if v["started"]), None)
    assert active == origin
    return dict(y=float(off/.020), radius=float(radius/.020),
                stamp=None if origin is None else 1000*float(at-origin))


def sim(files):
    output = []
    with signed() as evaluate:
        # The CL1750 history contains sixteen separate first drops, with repeated group IDs.
        def session(item):
            panel, f, _ = item
            return panel, f["seed"] if panel == 1750 else f["group"]

        for (panel, group), rows in groupby(study.streams(files), key=session):
            offers = list(rows)
            assert len(offers) == (1 if panel == 1750 else 6)
            cases = [(r["seed"], input_data.simulation(r["detections"])) for _, _, r in offers]
            # Commit the whole optical stream before consulting independent impact data.
            records = list(model.stream(cases))
            for record, (_, film, r) in zip(records, offers, strict=True):
                assert record["order"] == film["offer"] and record["key"] == film["seed"]
                record.update(panel=panel, group=group, actual=contact(evaluate, film, r))
                output.append(record)
    assert len(output) == 160
    return output


def samples(rows, stage, target):
    for r in rows:
        t, c = r[target], r["stage"].get(stage)
        if not t or not c or t["stamp"] is None:
            continue
        lead = t["stamp"] - c["read"]
        if target != "actual":
            lead -= 40.
        yield dict(key=r["key"], panel=r["panel"], y=t["y"], lead=lead, stage=stage,
                   later=r["order"]>0, **c_without_lead(c))


def c_without_lead(c):
    return dict(predicted=c["lead"], stable=c["stable"], memory=c["n"], **c["values"])


def timing(part, target):
    def one(age):
        s = [v for v in part if v["lead"]+40.-age >= 100.]
        return [len(s), sum(v["learn"]*v["y"] > 0 for v in s)]

    return dict(n=len(part), positive=sum(r["y"] > 0 for r in part),
                median=median(r["lead"] for r in part) if part else None,
                enough=[sum(r["lead"] >= d for r in part) for d in DEADLINES],
                correct=[sum(r["lead"] >= d and r["learn"]*r["y"] > 0 for r in part)
                         for d in DEADLINES],
                ages100=None if target=="actual" else [one(age) for age in (10,40,70)])


def deviation(part):
    # Evaluate above and below historical mean separately. Ties never count as correct.
    out = {}
    for sign, desc in ((1, "above"), (-1, "below")):
        subset = [r for r in part if r["memory"] and (r["y"]-r["mean"])*sign > 0]
        out[desc] = dict(n=len(subset), correct={
            m:sum((r[m]-r["mean"])*sign > 0 for r in subset) for m in model.MODES})
    return out


def compare(part):
    if not part:
        return dict(n=0)
    clear = [r for r in part if abs(r["y"]) > 1.]
    errors = {k:[abs(r["y"]-r[k]) for r in part] for k in model.MODES}
    out = dict(n=len(part), memory=sum(bool(r["memory"]) for r in part), clear=len(clear),
               positive=sum(r["y"]>0 for r in part), excess=deviation(part),
               positive_clear=sum(r["y"]>0 for r in clear), mae={}, correct={}, clear_correct={})
    for k in model.MODES:
        out["mae"][k] = mean(errors[k])
        out["correct"][k] = sum(r["y"]*r[k] > 0 for r in part)
        out["clear_correct"][k] = sum(r["y"]*r[k] > 0 for r in clear)
    against = {}
    for k in ("mean", "frozen"):
        diff = [a-b for a,b in zip(errors[k],errors["learn"],strict=True)]
        by_group = {}
        for r,d in zip(part,diff,strict=True):
            key = str(r["key"] if r["panel"] == "desk" else r["panel"])
            by_group.setdefault(key, []).append(d)
        gain = [(sum(diff)-sum(g))/(len(diff)-len(g)) for g in by_group.values()
                if len(g)<len(diff)]
        against[k] = dict(improved=sum(v>1.e-8 for v in diff), worsened=sum(v< -1.e-8 for v in diff),
                          gain=mean(diff), worst_omit=min(gain, default=None),
                          gained_side=sum(r[k]*r["y"]<=0<r["learn"]*r["y"] for r in part),
                          lost_side=sum(r["learn"]*r["y"]<=0<r[k]*r["y"] for r in part))
    out["against"] = against
    out["passed"] = all(out["mae"]["learn"] <= .9*out["mae"][k]
                        and out["clear_correct"]["learn"] >= out["clear_correct"][k]
                        and (d["worst_omit"] or 0.) > 0 for k,d in against.items())
    return out


def summary(rows, target):
    out = dict(offers=len(rows), labels=sum(bool(r[target]) for r in rows), stages={})
    for stage in CUES:
        both = list(samples(rows,stage,target))
        prospective = [v for v in both if v["lead"]>0]
        early = [v for v in both if v["lead"]>=100.]
        out["stages"][stage] = dict(
            seen=sum(stage in r["stage"] for r in rows), timing=timing(both,target),
            stable=timing([v for v in both if v["stable"]],target), early=compare(early),
            all=compare(prospective), first=compare([v for v in prospective if not v["later"]]),
            later=compare([v for v in prospective if v["later"]]))
    return out


def agreement(rows):
    pairs = [(r["kept"]["y"], r["actual"]["y"]) for r in rows if r["kept"] and r["actual"]]
    return dict(n=len(pairs), same=sum(x*y > 0 for x,y in pairs),
                clear=sum(abs(y)>1 for _,y in pairs),
                same_clear=sum(abs(y)>1 and x*y>0 for x,y in pairs),
                mae=mean(abs(x-y) for x,y in pairs))


def compute():
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    files = [PLAN, Path(__file__), study.MARGIN, fork.sim.CPP, fork.CONTACT,
             *(Path(m.__file__) for m in (model, model.eyes, model.grant_clock, desk_pace,
               input_data, input_data.lens, input_data.model, study, study.ref, fork, fork.sim))]
    pins = {}
    desk = [dict(r, panel="desk") for r in model.stream(input_data.desk(pins))]
    simulation = sim(files)
    pins.update({str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                 for p in files})
    stats = {"desk": {key:summary(desk,key) for key in ("kept","raw")}}
    for name, part in (("simulation", simulation), ("recent", simulation[120:])):
        stats[name] = {key:summary(part,key) for key in ("kept","raw","actual")}
        stats[name]["agreement"] = agreement(part)
    return dict(rows=dict(desk=desk, simulation=simulation), stats=stats, pins=pins,
                deadlines=DEADLINES, modes=model.MODES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = compute()
    path = ROOT/"results.json.gz"
    if args.record:
        blob = json.dumps(dict(result,cpu=cpu()), allow_nan=False).encode()
        with path.open("xb") as f:
            f.write(gzip.compress(blob, mtime=0))
    else:
        expected = json.loads(gzip.decompress(path.read_bytes()))
        expected.pop("cpu")
        assert json.loads(json.dumps(result, allow_nan=False)) == expected
    for key, group in result["stats"].items():
        rise = group["kept"]["stages"]["rise"]["later"]
        print(key, rise["n"], rise.get("passed"), rise.get("mae"))
    print("CPU", cpu())


if __name__ == "__main__":
    main()
