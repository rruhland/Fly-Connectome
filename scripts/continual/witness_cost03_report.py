"""CL2103. Report evidence and measured ratios without simulator imports."""
from collections import Counter
import json
from pathlib import Path

from . import witness_cost03 as study


def groups(d):
    sections = Counter()
    total = 0.
    for row in d["rows"]:
        total += row["cpu"]
        sections.update({key:v["cpu"] for key,v in row["sections"].items()})
    def combined(*keys):
        return sum(sections.pop(k,0.) for k in keys)
    summary = dict(stereo=combined("stereo"), overhead=combined("overhead"),
                   policy=combined("player"), approach=combined("approach","stand"),
                   clearance=combined("clearance"), impact=combined("impact_rollouts"),
                   opponent=combined("opponent_control","opponent_other","rank"),
                   active=combined("forces","arm_and_ball","control","active_contacts"),
                   other=combined("other"))
    if sections:
        raise ValueError("Unknown category")
    summary.update(children_and_scope=total-sum(summary.values()),total=total)
    return summary


def compare(data):
    audits = data["records"][:2]
    if [e["name"] for e in audits] != ["audit_stock","audit_batch"]:
        raise ValueError("Missing instrumented comparisons")
    def signatures(record):
        return [(row["signed"],row["proof"]) for row in record["rows"]]
    if signatures(audits[0])!=signatures(audits[1]):
        raise ValueError("Changed audit")
    runs = data["records"][2:]
    if [r["name"] for r in runs]!=["stock1","batch1","batch2","stock2"]:
        raise ValueError("Expected mirrored run order")
    expected = [b for a,b in signatures(audits[0])]
    totals = []
    for record in runs:
        if [b for a,b in signatures(record)]!=expected:
            raise ValueError("Changed native result")
        totals.append(dict(name=record["name"],
                      **{k:sum(row[k] for row in record["rows"]) for k in ("cpu","wall")}))
    stats = {}
    for k in ("cpu","wall"):
        a,b,c,d = [r[k] for r in totals]
        stats[k] = dict(stock=(a+d)/2,batch=(b+c)/2,ratio=(a+d)/(b+c))
    return dict(ordered=totals,counts=audits[1]["counters"],**stats)


def report():
    files = [study.ROOT/f"{key}.json" for key in ("witness","play","compare")]
    inputs = [json.loads(path.read_bytes()) for path in files]
    for record in inputs:
        if not all(study.base.sha(Path(p))==h for p,h in record["pins"].items()):
            raise ValueError("Changed evidence")
    witness,play,trials = inputs
    comparison = compare(trials)
    timing = comparison["cpu"]
    play_cpu = groups(play)["total"]
    total = play_cpu+timing["stock"]
    estimate = dict(profile_play_plus_stock=total, profile_play_plus_batch=play_cpu+timing["batch"],
                    ratio=total/(play_cpu+timing["batch"]))
    files.extend([Path(__file__),Path(study.__file__)])
    return dict(play=groups(play),witness=groups(witness),comparison=comparison,
                combined_estimate=estimate,cpu=sum(d["cpu"] for d in inputs),
                pins={str(p.resolve().relative_to(Path.cwd())):study.base.sha(p) for p in files})


if __name__ == "__main__":
    result = report()
    with (study.ROOT/"summary.json").open("x") as f:
        json.dump(result,f,allow_nan=False,indent=2)
        f.write("\n")
    print(result["comparison"],result["cpu"])
