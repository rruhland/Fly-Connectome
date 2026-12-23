"""Compare offline wrist timing and control logs with matched initial scenes."""
import argparse
import json
from pathlib import Path

import numpy as np

from .label_audit import paired
from .unwind_audit import compare, report


def verify(row,study):
    base = row["prior"]
    fields = ["scene","initial_tick","acquired"]
    if not study.startswith("controls"):
        fields += ["weight","carried","lead"]
    if study.startswith(("controls","boundary")):
        fields += ["timing","shutter","lag_ms","delay_ms"]
    for k,r in row.items():
        if any(r[field]!=base[field] for field in fields):
            raise ValueError(f"Unmatched initial conditions for {k}")
    if study.startswith("split"):
        for k,r in row.items():
            expected = row["relative"] if k in ("shutter","relative") else base
            delay = 24 if k in ("delivery","relative") else 39
            if (r["shutter"]!=expected["shutter"] or r["delay_ms"]!=delay or
                    r["timing"][0]!=base["timing"][0] or r["lag_ms"]!=base["lag_ms"]):
                raise ValueError("Unmatched shutter or capture delay")
    if study=="timing":
        from .cadence_score import TIMING
        for k,(rate,optics,saving) in TIMING.items():
            a = row[k]
            if (tuple(a["timing"])!=(rate,optics,saving) or
                    a["delay_ms"]!=(39 if optics==20 else 24) or
                    a["lag_ms"]!=base["lag_ms"]-saving):
                raise ValueError("Incorrect clock or delay intervention")
        for name,prompt in (("prior","prompt20"),("relative","prompt30")):
            a,b = row[name],row[prompt]
            if (a["lag_ms"]-b["lag_ms"]!=25 or
                    any(a[key]!=b[key] for key in ("at","cue","shutter","delay_ms"))):
                raise ValueError("Command delay changed release observations")
        for x,y in (("short","relative"),("long","prior")):
            if any(row[x][j]!=row[y][j] for j in ("shutter","delay_ms","lag_ms")):
                raise ValueError("Frame clock intervention changed other delays")


def differences(panels,role,control):
    score = paired(panels,role,control)
    wins,losses = (sum(x[i] for x in score["counts_wins_losses"].values()) for i in (1,2))
    three = compare(panels,role,control)
    return dict(control=control,gained=wins,lost=losses,without_best=score["without_best"],
                three_gained=three["gained"],three_lost=three["lost"])


def audit(panels):
    families = {p["study"] for p in panels}
    if len(families)!=1:
        raise ValueError("Audit one study at a time")
    study = families.pop()
    rows = []
    seeds = set()
    for panel in panels:
        for c in panel["cases"].values():
            for j,row in enumerate(c["rows"]):
                seed = c["first"]+j
                if seed in seeds:
                    raise ValueError("Duplicated draw")
                seeds.add(seed)
                verify(row,study)
                rows.append(row)
    result = {}
    for k,v in report(panels).items():
        trials = [row[k] for row in rows]
        hits = [a for a in trials if a["trigger"] and a["hits"]]
        lead = [a["hits"][0]["ms"]-a["at"] for a in hits]
        control = "relative" if k=="prompt30" else "prior"
        gain = [row[control]["at"]-a["at"] for a,row in zip(trials,rows)
                if row[control]["trigger"] and a["trigger"] and a["at"]<row[control]["at"]]
        stats = {j:v[j] for j in ("n","acquired","triggered","settled","up","repeat",
                                  "early","changed","triple_return","assisted","edge")}
        stats.update(premature=sum(a["early"] for a in trials),contacts=len(hits),
                     lead_ms=float(np.median(lead)) if lead else None,
                     queue_late=sum(dt<=a["lag_ms"] for dt,a in zip(lead,hits)),
                     wrist_seen=sum(a["wrist_ms"] is not None and a["wrist_ms"]<=a["hits"][0]["ms"]
                                    for a in hits),
                     boundary=sum(a["cue"]=="boundary" for a in trials),
                     earlier=len(gain),median_advance_ms=float(np.median(gain)) if gain else None)
        stats.update(differences(panels,k,control))
        result[k] = stats
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths",type=Path,nargs="+")
    a = cli.parse_args()
    print(json.dumps(audit([json.loads(path.read_bytes()) for path in a.paths]),allow_nan=False,indent=2))
