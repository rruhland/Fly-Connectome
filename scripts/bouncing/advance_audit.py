"""Check the opening intervention against matched simulated scenes and motor logs."""
import argparse
import json
from pathlib import Path

from .cadence_audit import differences, verify
from .sluggish_score import wrist_drives
from .unwind_audit import report


def check(row,fork):
    verify(row,"controls")
    if fork:
        verify(row,"fork")
    start = row["prior"]
    for k,r in row.items():
        if fork and (r["at"],r["cue"])!=(start["at"],start["cue"]):
            raise ValueError("Different release cue before motor intervention")
        if r["extra"] is not None:
            if r["weight"]!=0. or any(x<0 for x in r["extra"]):
                raise ValueError("Invalid opening allowance")
            if r["paid"] is not None and any(p<0 or p>x for p,x in
                                               zip(r["paid"],r["extra"],strict=True)):
                raise ValueError("Invalid second-step discount")
        if not r["targets"] or k in ("reset","hold"):
            continue
        first = r["targets"][0]
        if max(abs(x) for x in first[2:5])>20:
            raise ValueError("First pitch target exceeded step cap")
        if fork and k!="all":
            base = start["targets"][0]
            if first[:4]+first[5:]!=base[:4]+base[5:] or first[4]>base[4]:
                raise ValueError("Unexpected joint or direction on first step")


def opening(r,slack):
    """Partition first impacts on the wrist-only drives. Scoring only."""
    if r["at"] is None or not r["hits"]:
        return "missing"
    impact = r["hits"][0]["ms"]
    if impact<=r["at"]+r["lag_ms"]:
        return "late"
    # Targets are encoder ticks relative to the resting command. While the
    # wrist is stationary it needs to cross the simulated slack to start.
    for t,_,_,_,wrist,_ in r["targets"]:
        if t+r["lag_ms"]>=impact:
            break
        if abs(wrist)*360/4095>slack:
            return "lift" if wrist<0 else "down"
    return "short"


def audit(panels):
    families = {p["study"][:-2] for p in panels}
    if len(families)!=1:
        raise ValueError("Expected one opening study")
    family = families.pop()
    fork = family in ("pilot","memory")
    wrist = family not in ("mixed","changed","general")
    bodies = wrist_drives({30}) if wrist else {}
    seeds = set()
    rows = []
    for p in panels:
        history = {}
        for group,c in p["cases"].items():
            for i,row in enumerate(c["rows"]):
                seed = c["first"]+i
                if seed in seeds:
                    raise ValueError("Duplicate release")
                seeds.add(seed)
                check(row,fork)
                if family in ("predict","general"):
                    for k in ("relative","cold","frozen"):
                        if row[k]["previous"]!=history.get(k):
                            raise ValueError("Unexpected second-step history")
                        if row[k]["following"] is not None:
                            history[k] = row[k]["following"]
                rows.append((group,row))
    scores = {}
    for k,v in report(panels).items():
        runs = [row[k] for _,row in rows]
        score = {key:v[key] for key in ("n","acquired","triggered","settled","up","repeat",
                                         "early","changed","triple_return")}
        score.update(requested=sum(bool(r["extra"] and any(r["extra"])) for r in runs),
                     discounted=sum(bool(r["paid"] and any(r["paid"])) for r in runs),
                     wrist_seen=sum(r["wrist_ms"] is not None and bool(r["hits"]) and
                                    r["wrist_ms"]<=r["hits"][0]["ms"] for r in runs))
        if wrist:
            states = [opening(row[k],bodies[group+"_30"].slack) for group,row in rows]
            score.update({key:states.count(key) for key in ("missing","late","short","down","lift")})
        score.update(differences(panels,k,"prior"))
        scores[k] = score
    return scores


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths",type=Path,nargs="+")
    args = cli.parse_args()
    print(json.dumps(audit([json.loads(p.read_bytes()) for p in args.paths]),indent=2))
