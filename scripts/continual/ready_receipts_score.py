"""CL1607. Grade numeric Ready comparisons on archived development recordings."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
import sys

from . import ready_receipts as reader
from . import ready_feedback_score as export, receipt_bundle as package

ROOT = Path("artifacts/cl1607_ready_receipts")
SOURCE = Path("artifacts/cl1442_renew_motion")
HOLD = Path("artifacts/cl1458_support_hold/results.json")
REAL = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:"
PROTOCOL = "8d92f9c24e97b77b46c65f0faea6c9cf50f8c703ec13507639babbd711cbf61a"


def convert(raw):
    """Simulated overlay. Point presence alone matters. No true ball coordinates."""
    data = export.convert(raw)
    data.update(home=[0.]*5, limits=[[-34*reader.COUNT, 34*reader.COUNT] for _ in range(5)])
    data["summary"].update(end="Optical stream expired", cycles=len(data["exchanges"]),
                           captures=len(data["samples"]))
    points = (p for t in raw["trace"] for p in t["obs"]["samples"])
    for sample, point in zip(data["samples"], points, strict=True):
        sample["point"] = None if point is None else [0., point["y"], point["z"]]
    return data


def with_terminal(data):
    """Unacknowledged observation after the final receipt, with a camera sample."""
    prior = data["exchanges"][-1]
    now = prior["sampled"] + 1/30
    terminal = dict(sampled=now, q=prior["q"][:5], ref=prior["issued"][:5])
    return dict(data, terminal_feedback=terminal,
                summary=dict(data["summary"], captures=len(data["samples"])+1),
                samples=data["samples"]+[dict(sampled=now, stamp=now-.005, point=None)],
                marks=data["marks"]+[[None, None, None]],
                onset=dict(wrist=data["onset"]["wrist"]+[None]))


def challenge(data, before, base, expected, after):
    """Faults vary independently. No failed session can teach a later session."""
    def copy():
        s = reader.Session()
        s.profile = reader.receipt_identity.Session(before)
        return s

    results = Counter()
    terminal = with_terminal(data)
    session = copy()
    actual, audit = session.replay(terminal)
    assert audit == expected and actual["comparisons"] == base["comparisons"]
    assert actual["terminal_frames"] == 1 and session.profile.save() == after
    results["terminal_ok"] += 1
    try:
        copy().profile.replay(terminal)
    except ValueError as exc:
        if "Camera delivery after last exchange" not in str(exc):
            raise
        results["old_terminal_rejected"] += 1
    fault = dict(data, summary=dict(data["summary"], end="Timing discontinuity", interval_fault={}))
    session = copy()
    actual, audit = session.replay(fault)
    assert actual["lesson"] == "interrupted" and session.profile.save() == before
    assert actual["comparisons"] == base["comparisons"] and audit == expected
    results["fault_without_write"] += 1
    old = copy().profile.replay(fault)
    results["old_fault_learned"] += int(old["lesson"] == "learned")
    sample = next(s for s in data["samples"] if s["sampled"] >= data["active"])
    bad = dict(data, table_processing=[[sample["stamp"], sample["sampled"]+.001, True]])
    session = copy()
    try:
        session.replay(bad)
    except ValueError as exc:
        assert "processed after" in str(exc)
        assert session.profile.save() == before
        results["late_frame_rejected"] += 1
    else:
        raise AssertionError("Late frame accepted")
    old = copy().profile.replay(bad)
    results["old_late_learned"] += int(old["lesson"] == "learned")
    return results


def score(raw, session, expected, online):
    data = convert(raw)
    start = session.profile.save()
    # Both readouts see the exact same pre-drop profile and recorded receipts.
    _, legacy = reader.review(data, session.profile, actor=reader.renew_stream.Attempt)
    result, proposals = session.replay(data)
    counts = Counter()
    if result["lesson"] == "inactive":
        assert not proposals and not legacy and not result["comparisons"] and start == session.profile.save()
        return dict(seed=raw["seed"], wait=1)
    assert [v["i"] for v in proposals] == [v["i"] for v in legacy]
    if online:
        counts.update(challenge(data, start, result, proposals, session.profile.save()))
    active = [t for t in raw["trace"] if t["started"]]
    decisions = {i:t for i,t in enumerate(active) if t["choice"]}
    assert list(decisions) == [v["i"] for v in proposals]
    assert all(v["i"] < result["cut"] for v in result["comparisons"])
    assert len(result["comparisons"]) == sum(v["i"] < result["cut"] for v in proposals)
    support = [t for t in active if not t["stopped"]]
    observed = min(result["cut"], len(support))
    assert observed == expected["cut"], (raw["seed"], observed, expected["cut"])
    counts.update(active=1, decisions=len(proposals), supported=len(result["comparisons"]),
                  learned=int(result["lesson"] == "learned"), cuts=int(observed < len(support)),
                  supported_limited=result["limited"], cut_length=observed)
    wrong, max_new, max_old = [], 0., 0.
    for new, old in zip(proposals, legacy, strict=True):
        index = new["i"]
        t = active[index]
        prev = active[index-1]["issued"] if index else raw["prefix"]["origin"]
        actual = [round((x-y)*4096/360) for x,y in zip(t["issued"][1:4], prev[1:4], strict=True)]
        assert new["issued"] == actual == old["issued"]
        assert new["renewed"] == old["renewed"] == bool(t.get("renewed"))
        assert abs(new["ms"]-(t["obs"]["now"]-active[0]["obs"]["now"])*1000) <= 1e-5
        assert all(abs(d) <= 8 and abs(round(x*4096/360)+d) <= 34
                   for x,d in zip(prev[1:4], new["delta"], strict=True))
        max_new = max(max_new, abs(new["ratio"]-t["choice"]["ratio"]))
        max_old = max(max_old, abs(old["ratio"]-t["choice"]["ratio"]))
        match, baseline = new["delta"] == actual, old["delta"] == actual
        if not match or not baseline:
            wrong.append(dict(index=index, actual=actual, old=old["delta"], new=new["delta"],
                              supported=index < result["cut"]))
        flags = dict(match=match, prior_match=baseline, saved=match and not baseline,
                     displaced=baseline and not match, renewed=new["renewed"], limited=new["limited"],
                     retained_match=index < result["cut"] and match,
                     retained_old=index < result["cut"] and baseline, first=not raw["offer"],
                     first_match=not raw["offer"] and match,
                     late_match=new["renewed"] and match)
        counts.update({k:int(v) for k,v in flags.items()})
    return dict(seed=raw["seed"], counts=dict(counts), old_error=max_old, error=max_new, changes=wrong)


def desk(pins, clocks):
    def load(name):
        key = f"{REAL}artifacts/real_bouncing/desk65/{name}.csv"
        content = subprocess.check_output(["git", "show", key])
        pins[key] = sha256(content).hexdigest()
        return list(csv.DictReader(content.decode().splitlines()))

    samples, log, attempts = [load(name) for name in ("optical", "readings", "attempts")]
    rows = []
    for key in map(str, range(51, 59)):
        reads = [r for r in log if r["id"] == key]
        batches = defaultdict(list)
        for f in samples:
            if f["id"] == key and float(f["read_ms"]) >= 0:
                batches[float(f["read_ms"])].append((float(f["frame_ms"])*.001, f["point"] == "1"))
        state = reader.Support()
        failed = []
        row = dict(id=key, ending=next(a["end"] for a in attempts if a["id"] == key),
                   reads=len(reads), images=sum(map(len, batches.values())),
                   empty=len(reads)-len(batches), multiple=sum(len(v)>1 for v in batches.values()))
        for i, (r, reference) in enumerate(zip(reads, clocks[key], strict=True)):
            now = float(r["read_ms"])
            reason = state.read(now*.001, batches.pop(now, []))
            assert (reason is None) == reference["ok"]
            if reason:
                failed.append(i)
        assert not batches
        row["cut"] = failed[0] if failed else len(reads)
        row["unsupported"] = len(failed)
        if failed:
            i = failed[0]
            def angles(r, source):
                return [float(r[source+"_"+j+"_deg"]) for j in ("shoulder","elbow","wrist")]

            row["changed_at_cut"] = angles(reads[i], "cmd") != angles(reads[i-1], "cmd")
            row["encoder_motion"] = any(angles(r, "enc") != angles(reads[i], "enc")
                                        for r in reads[i+1:i+4])
        rows.append(row)
    return rows


def evaluate():
    assert sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest() == PROTOCOL
    sources = [ROOT/"PROTOCOL.md", Path(__file__), Path(reader.__file__),
               Path("tests/test_ready_receipts.py"), HOLD, SOURCE/"results.json"]
    deps = package.SOURCES + ["receipt_bundle", "ready_feedback_score", "ready_report_score",
                              "paddle_future_score"]
    sources += [Path("scripts/continual")/(k+".py") for k in deps]
    sources += [Path("artifacts")/k for k in package.PARAMETERS]
    sources += [Path("scripts/continual")/(k+".cjs") for k in
                ("action_identity", "delayed_contacts", "continuous_ready", "execution_memory", "renew_motion")]
    hold = json.loads(HOLD.read_bytes())
    pins = {}
    for name in ("practice", "attempt", "sandbox_stream", "ready", "desk"):
        key = REAL+"scripts/bouncing/"+name+".py"
        pins[key] = sha256(subprocess.check_output(["git", "show", key])).hexdigest()
    hardware = desk(pins, hold["clocks"])
    panels = {}
    for panel in ("cl1420", "cl1434"):
        for mode in ("vision", "frozen"):
            name = panel+"_"+mode
            checks = {v["seed"]:v["native"] for v in hold["results"][name]["rows"]}
            totals = Counter()
            rows = []
            for g in range(4):
                path = SOURCE/panel/mode/"local"/f"part-{g}.json.gz"
                assert sha256(path.read_bytes()).hexdigest() == hold["pins"][str(path)]
                sources.append(path)
                session = reader.Session(learn=mode == "vision")
                for raw in json.loads(gzip.decompress(path.read_bytes())):
                    row = score(raw, session, checks.get(raw["seed"]), mode == "vision")
                    totals.update(row.get("counts", {"wait":1}))
                    rows.append(row)
            assert len(rows) == 36 and totals["active"] == 32 and totals["wait"] == 4
            panels[name] = dict(counts=dict(totals), rows=rows,
                                old_error=max(r.get("old_error",0.) for r in rows),
                                error=max(r.get("error",0.) for r in rows))
            print(name, panels[name]["counts"], flush=True)
    pins.update({str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in sources})
    return dict(pins=pins, desk=hardware, panels=panels)


if __name__ == "__main__":
    result = evaluate()
    path = ROOT/"results.json"
    contents = (json.dumps(result, sort_keys=True, allow_nan=False)+"\n").encode()
    if sys.argv[1:] == ["--verify"]:
        assert path.read_bytes() == contents
    elif sys.argv[1:]:
        raise SystemExit("Use --verify or no arguments")
    else:
        with path.open("xb") as f:
            f.write(contents)
    print("CPU s", sum(sum(resource.getrusage(kind)[:2])
                       for kind in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)))
