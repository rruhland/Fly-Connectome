"""CL850. Check prequential joint-change forecasts on both CL847 paths."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
from statistics import mean
import subprocess
from time import process_time

ROOT = Path("artifacts/cl850_pitch_receipts")
ORIGINAL = ROOT.parent / "cl845_clock_replication"
WHOLE = ROOT.parent / "cl847_clock_ends"
SCRIPT = Path("scripts/continual/pitch_receipts.cjs")
ROLES = ("carry", "frozen")
MODELS = ("fit", "prior", "repeat")
STEP = 360/4096


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def load():
    source = WHOLE / "results.json"
    d = json.loads(source.read_text())
    hashes = dict(d["hashes"])
    for p, expected in hashes.items():
        assert digest(Path(p)) == expected
    for p in (source, SCRIPT, SCRIPT.with_suffix(".py"), ROOT / "PROTOCOL.md",
              ROOT.parent / "cl758_table_tool/prior.json",
              *(SCRIPT.with_name(k+".cjs") for k in ("common_lift", "joint_moments", "motion_credit",
                                                    "execution_memory", "face_response", "action_identity"))):
        hashes[str(p)] = digest(p)
    def read(p):
        assert str(p) in hashes
        return json.loads(gzip.decompress(p.read_bytes()))
    history = read(ORIGINAL / "history.json.gz")
    records = []
    scores = {(r["seed"], k): r for k in ROLES for r in d["groups"][k]}
    for g in range(4):
        for r in read(ORIGINAL / f"part-{g}.json.gz"):
            k, seed = r["role"], r["seed"]
            if k not in ROLES:
                continue
            prediction = history["predictions"][seed-84501]
            assert prediction["carry"] == prediction["frozen"]
            if r["level"] is not None:
                if r["end"] is None:
                    tail = read(WHOLE / f"{k}-{seed}-8.json.gz")
                    assert (tail["seed"], tail["role"]) == (seed, k)
                    r["trace"].extend(tail["trace"])
                    r["contacts"], r["end"] = tail["contacts"], tail["end"]
                score = scores[seed, k]
                assert r["end"] == score["end"] and r["end"] is not None
                assert [h["speed"] > .05 and h["rise"] >= .045 for h in r["contacts"]] == score["active"]
                r["score"] = score
            assert [t["i"] for t in r["trace"]] == list(range(-15, len(r["trace"])-15))
            records.append(r)
    assert len(records) == 32
    return records, hashes


def predict(records):
    payload = [dict(role=r["role"], origin=r["prefix"]["origin"],
                    trace=[{k: t[k] for k in ("i", "started", "stopped", "issued", "readout", "measured")}
                           for t in r["trace"]]) for r in records]
    result = subprocess.run(["node", str(SCRIPT)], input=json.dumps(payload), capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def diff(a, b):
    return [x-y for x, y in zip(a, b, strict=True)]


def intervals(rows):
    out = []
    for t, nxt in zip(rows, rows[1:]):
        if not t["enabled"] and not t["stop"]:
            continue
        if t["stop"]:
            assert not any(t["u"])
        out.append(dict(i=t["i"], stop=t["stop"], u=t["u"],
                        continuous=diff(nxt["measured"], t["measured"]), encoder=diff(nxt["q"], t["q"]),
                        **{k: t[k] for k in MODELS}))
    return out


def contact_stats(row, i):
    metrics = row["score"]
    hits = [dict(time=t, speed=v, rise=h, radius=r, active=ok)
            for (v, h, r, t), ok in zip(metrics["contacts"], metrics["active"], strict=True)]
    return dict(hits=hits, longest=metrics["longest"], active=sum(metrics["active"]), end=row["end"],
                before=sum(h["time"] <= i/30 for h in hits),
                next_ms=next(((h["time"]-i/30)*1000 for h in hits if h["time"] > i/30), None))


def analyze(a, b, pa, pb):
    assert (a["role"], b["role"]) == ROLES
    assert all(a[k] == b[k] for k in ("seed", "sign", "angle", "level", "estimate", "prefix", "flex"))
    row = dict(seed=a["seed"], flex=a["flex"], wait=a["level"] is None, sign=a["sign"])
    j = next((ix for ix, (t, s) in enumerate(zip(a["trace"], b["trace"])) if t["issued"] != s["issued"]), None)
    upto = len(a["trace"]) if j is None else j+1
    for t, s in zip(a["trace"][:upto], b["trace"][:upto], strict=True):
        assert all(t[k] == s[k] for k in ("i", "measured", "obs", "started", "stopped"))
    if j is None:
        assert not any(t["started"] for r in (a, b) for t in r["trace"])
        return dict(row, first=None)
    t, s = a["trace"][j], b["trace"][j]
    i = t["i"]
    assert t["issued"][::4] == s["issued"][::4]
    shared = ("h", "pitch", "aim", "speed", "demand")
    assert all(t["readout"][k] == s["readout"][k] for k in shared)
    row.update(first=i, target={k: t["readout"][k] for k in shared},
               previous=a["trace"][j-1]["issued"][1:4],
               delta_ticks=[round(x/STEP) for x in diff(t["issued"], s["issued"])[1:4]],
               measured_change=next((x["i"] for x, y in zip(a["trace"], b["trace"])
                                     if x["measured"] != y["measured"]), None),
               encoder_change=next((x["i"] for x, y in zip(pa, pb) if x["q"] != y["q"]), None))
    for r, predictions in ((a, pa), (b, pb)):
        read = r["trace"][j]["readout"]
        row[r["role"]] = dict(contact_stats(r, i), intervals=intervals(predictions),
                              prior_writes=sum(any(x["u"]) for x in predictions[:j]),
                              readout=read, delivered=predictions[j]["u"])
    ca, cb = (row[k]["hits"] for k in ROLES)
    assert row["carry"]["before"] == row["frozen"]["before"]
    row["activity_changes"] = [n+1 for n in range(max(len(ca), len(cb)))
                               if (n < len(ca) and ca[n]["active"]) != (n < len(cb) and cb[n]["active"])]
    return row


def windows(row, role):
    data = row[role]["intervals"]
    active = [r for r in data if not r["stop"]]
    first = [r for r in active if r["i"] >= row["first"]][:5]
    assert len(first) == 5 and first[0]["i"] == row["first"]
    expiry = [r for r in data if r["stop"]][:5]
    return dict(first=first[:1], five=first, enabled=active, held=[r for r in active if not any(r["u"])],
                expiry=expiry, full_expiry=expiry if len(expiry) == 5 else [])


def errors(samples, target):
    result = {}
    for name in MODELS:
        vectors = [diff(s[name], s[target]) for s in samples]
        by_axis = [mean(map(abs, vals)) for vals in zip(*vectors)]
        result[name] = dict(axes=by_axis, mae=mean(by_axis))
    return result


def grade(rows):
    scores = {}
    for role in ROLES:
        covered = {r["seed"]: windows(r, role) for r in rows if r["first"] is not None}
        scores[role] = {}
        for window in next(iter(covered.values())):
            sets = {seed: d[window] for seed, d in covered.items() if d[window]}
            entry = dict(n=len(sets), intervals=sum(map(len, sets.values())))
            for target in ("continuous", "encoder"):
                values = {str(seed): errors(data, target) for seed, data in sets.items()}
                summary = {}
                for model in MODELS:
                    axes = [mean(v) for v in zip(*(r[model]["axes"] for r in values.values()))]
                    summary[model] = dict(axes=axes, mae=mean(axes)) if axes else None
                gain = {s: v["prior"]["mae"]-v["fit"]["mae"] for s, v in values.items()}
                entry[target] = dict(summary, by_seed=values, better=[s for s in gain if gain[s] > 1e-10],
                                     worse=[s for s in gain if gain[s] < -1e-10])
            scores[role][window] = entry
    return scores


def contrasts(rows):
    """Exploratory paired differences at the single common decision state."""
    cases = []
    for row in rows:
        if row["first"] is None:
            continue
        a, b = (windows(row, k)["first"][0] for k in ROLES)
        delta = {k: diff(a[k], b[k]) for k in (*MODELS, "continuous", "encoder")}
        assert not any(delta["prior"]) and not any(delta["repeat"])
        assert not any(delta["encoder"])
        cases.append(dict(seed=row["seed"], **delta))
    return dict(cases=cases, errors=errors(cases, "continuous"),
                sign=[dict(changed=sum(v["continuous"][i] != 0 for v in cases),
                           correct=sum(v["continuous"][i]*v["fit"][i] > 0 for v in cases))
                      for i in range(3)])


def report():
    records, hashes = load()
    preds = predict(records)
    rows = [analyze(*records[i:i+2], *preds[i:i+2]) for i in range(0, len(records), 2)]
    return dict(hashes=hashes, rows=rows, scores=grade(rows), exploratory=contrasts(rows))


if __name__ == "__main__":
    start = process_time()
    result = report()
    (ROOT / "results.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    print("Python CPU", process_time()-start, "Node CPU", child.ru_utime+child.ru_stime)
