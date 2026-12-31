"""CL1989. Recompute chronological evidence and pooled timing ratios offline."""
import gzip
import json
from .court_speed_bench import ROOT, SOURCE, PLAN, sha, identity, fingerprint


def load(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def require(value, why):
    if not value:
        raise ValueError(why)


def validate(path):
    report = load(path)
    n = len(report["rows"])
    stage = report["stage"]
    label = report["label"]
    source = report["source_label"]
    require(n in (1, 2, 3, 4, 24) and stage in ("play", "replay"), "Incomplete run")
    require(path.name == f"{label}_{stage}.json", "Wrong run")
    require(sha(ROOT/"PROTOCOL.md") == report["protocol"] == PLAN, "Changed protocol")
    require(sha(SOURCE/"files.sha256") == report["source_files"], "Changed archive")
    require(sha(SOURCE/"high.json") == report["source_witness"], "Changed witness")
    witness = load(SOURCE/"high.json")["rows"][:n]
    if stage == "replay":
        proof = load(ROOT/f"{label}_proofs.json")
        require(fingerprint(proof["rows"]) == fingerprint(witness), "Changed replay proof")
    else:
        require(label == source, "Incorrect tape link")
    last = None
    for i, row in enumerate(report["rows"]):
        tape = ROOT/f"tapes_{source}/high-{i}.json.gz"
        require(sha(tape) == row["tape"], "Changed gameplay record")
        data = load(tape)
        archived = SOURCE/f"high-{i}.json.gz"
        expected = identity(load(archived))
        require(identity(data) == expected, "CL1979 mismatch")
        require(data["i"] == row["i"] == i, "Wrong start index")
        require(i == 0 or data["before"] == last, "Broken chronological carry")
        last = data["after"]
        game = data["game"]
        require(row["score"] == game["returns"] == witness[i]["score"], "Wrong counter")
        require(row["points"] == len(game["points"]), "Wrong number of points")
        require(row["images"] == len(game["samples"]), "Wrong overhead count")
        require(row["controls"] == sum(len(p["actions"]) for p in game["points"]), "Wrong steps")
        if stage == "play":
            require(row["source"] == sha(archived) and row["identity"] == expected, "Wrong source")
        else:
            require(proof["pins"][str(tape)] == row["tape"], "Unrelated replay")
            require(row["proof"] == fingerprint(witness[i]), "Wrong proof identity")
    return report


def pooled(rows):
    """Both orders use fresh workers. Compare total CPU, then elapsed time."""
    require(len(rows) == 4, "Expected two matched pairs")
    groups = {"stock": (rows[0], rows[3]), "candidate": (rows[1], rows[2])}
    result = {}
    for clock in ("cpu", "wall"):
        costs = {side: [sum(r[clock] for r in job["rows"]) for job in pair]
                 for side, pair in groups.items()}
        result[clock] = dict(**costs, ratio=sum(costs["stock"])/sum(costs["candidate"]))
    return result


ORDER = ("ref1", "fast1", "fast2", "ref2")


def totals(report):
    rows = report["rows"]
    result = {field: sum(r[field] for r in rows)
              for field in ("controls", "points", "images", "score", "cpu", "wall")}
    result.update(games=len(rows), worker_cpu=report["total_cpu"],
                  outside_loop_cpu=report["total_cpu"]-result["cpu"])
    return result


def paired(stage, order=ORDER):
    reports = [validate(ROOT/f"{name}_{stage}.json") for name in order]
    for k, report in enumerate(reports):
        require(not report["profile"] and len(report["rows"]) == 4, "Bad timing screen")
        require(report["indexed"] == (k in (1, 2)), "Wrong ABBA order")
        require(("loops" in report) == (order == NATIVE and k in (1, 2)),
                "Wrong isolated check engine")
        if stage == "replay":
            require(report["source_label"] == ("fast1" if k < 2 else "fast2"),
                    "Unmatched stock verification")
    costs = pooled(reports)
    costs["workers"] = {r["label"]: totals(r) for r in reports}
    return costs


NATIVE = ("original1", "loops1", "loops2", "original2")


def confirmation():
    run = validate(ROOT/"full_play.json")
    require(run["indexed"] and "loops" in run and len(run["rows"]) == 24, "Incomplete comparison")
    expected = load(SOURCE/"high.json")["rows"]
    full = dict(play=totals(run), checks=run["loops"])
    for mode in ("stock", "loops"):
        path = ROOT/f"full_{mode}_proofs.json"
        proof = load(path)
        report = load(ROOT/f"full_{mode}.json")
        require(report["proof"] == sha(path) and report["mode"] == mode, "Changed native proof")
        require(report["source"] == sha(SOURCE/"high.json"), "Changed stock source")
        require(report["records"] == fingerprint(proof["rows"]) == fingerprint(expected),
                "CL1979 replay mismatch")
        require(report["loops"] == (None if mode == "stock" else run["loops"]), "Wrong engine")
        for row in run["rows"]:
            path = ROOT/f"tapes_full/high-{row['i']}.json.gz"
            require(proof["pins"][str(path)] == row["tape"], "Unrelated full-game proof")
        full[mode] = report
    full["worker_cpu_ratio"] = full["stock"]["cpu"]/full["loops"]["cpu"]
    return full


def summary():
    result = {stage: paired(stage) for stage in ("play", "replay")}
    result["native"] = paired("replay", NATIVE)
    profiles = (validate(ROOT/p) for p in ("baseline_play.json", "baseline_replay.json",
                                           "indexed_replay.json"))
    result["profiles"] = {r["label"]+"_"+r["stage"]: totals(r) for r in profiles}
    result["target_met"] = {k: result[k]["cpu"]["ratio"] >= 1.5 for k in ("play", "replay", "native")}
    result["probe"] = load(ROOT/"probe.json")
    result["confirmation"] = confirmation()
    result["extra"] = {}
    for label in ("check", "loop_profile", "loop_pilot"):
        run = validate(ROOT/f"{label}_replay.json")
        result["extra"][label] = dict(totals=totals(run), loops=run["loops"])
    checks = result["extra"]["check"]["loops"]
    for key in ("approach", "stand"):
        require(checks[key] == checks[key+"_checked"] > 0, "Incomplete component comparison")
    workers = [load(p) for stage in ("play", "replay") for p in sorted(ROOT.glob(f"*_{stage}.json"))]
    result["cpu"] = (sum(r["total_cpu"] for r in workers) + result["probe"]["total_cpu"] +
                     sum(result["confirmation"][k]["cpu"] for k in ("stock", "loops")))
    return result


if __name__ == "__main__":
    result = summary()
    with (ROOT/"summary.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result, indent=2))
