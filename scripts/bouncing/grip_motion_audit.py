"""Check matched non-drops and releases from a shared initial scene."""
import argparse
import json
from pathlib import Path

from .cadence_audit import differences, verify
from .carried_audit import score
from .unwind_audit import report


def index(panels,release):
    rows = {}
    for panel in panels:
        if panel["study"].startswith("fall_")!=release:
            raise ValueError("Unexpected release study")
        for name,group in panel["cases"].items():
            for i,row in enumerate(group["rows"]):
                seed = group["first"]+i
                if seed in rows:
                    raise ValueError("Duplicate scene")
                verify(row,"controls")
                verify(row,"fork")
                for r in row.values():
                    if (r["carried"] or r["weight"]!=0. or r["case"]!=row["prior"]["case"] or
                            not release and (r["hits"] or r["end"]!="carried")):
                        raise ValueError("Mismatched starting state or motion")
                    if r["at"]!=row["prior"]["at"] and not r["vetoes"]:
                        raise ValueError("Unexplained change in release time")
                rows[seed] = name,row
    return rows


def pair(a,b):
    if a.keys()!=b.keys():
        raise ValueError("Different scenes across motion conditions")
    for seed,(name,held) in a.items():
        other,fall = b[seed]
        verify(dict(prior=held["prior"],fall=fall["prior"]),"controls")
        def prefix(row):
            return [x for x in row["prior"]["trace"] if x[0]<0]
        if name!=other or prefix(held)!=prefix(fall):
            raise ValueError("Different drive or observed pause")


def audit(panels):
    drops = [p for p in panels if p["study"].startswith("fall_")]
    held = index([p for p in panels if not p["study"].startswith("fall_")],False)
    released = index(drops,True)
    pair(held,released)
    result = {}
    for k,v in report(drops).items():
        s = {key:v[key] for key in ("n","acquired","triggered","up","settled","repeat",
                                     "early","changed","triple_return")}
        s.update(differences(drops,k,"prior"))
        s["missed"] = sum(r["prior"]["trigger"] and not r[k]["trigger"]
                          for _,r in released.values())
        result[k] = dict(held=score([row for _,row in held.values()],k),released=s)
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths",type=Path,nargs="+")
    args = cli.parse_args()
    print(json.dumps(audit([json.loads(p.read_bytes()) for p in args.paths]),indent=2))
