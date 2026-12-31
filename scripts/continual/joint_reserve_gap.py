"""CL2020. Descriptive clearance at every displaced opening on weak offers."""
import csv
import json
from time import process_time
import numpy as np

from .joint_reserve_report import ROOT, load, old


def matched(games, detail):
    for i,group in enumerate(games["initial"]):
        for j,row in enumerate(group[1:],start=1):
            earlier = games["prior"][i][j]
            if bool(row["power"])==bool(earlier["power"]):
                continue
            k = "initial" if row["power"] else "prior"
            idx = i*(len(group)-1)+j-1
            gap = detail[k]["clearance"]["peak_mm"][idx][0]
            a,b = (v["hits"][1] for v in (earlier,row))
            yield dict(history=i,offer=j+1,settling=old.SIGNS[i%3],choice=row["choice"],
                       result="gain" if row["power"] else "loss",
                       old_lift_mm_s=1000*a[0],new_lift_mm_s=1000*b[0],
                       old_rise_mm=1000*a[1],new_rise_mm=1000*b[1],
                       awarded_clearance_mm=gap)


def main():
    start = process_time()
    score = load(ROOT/"report.json.gz")["panels"]["weak"]
    games = load(ROOT/"weak.json.gz")["games"]
    outcomes = list(matched(games,score["detail"]))
    with (ROOT/"openings.csv").open("x",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(outcomes[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(outcomes)
    checks = {}
    for mode,row in score["detail"].items():
        if "clearance" not in row:
            continue
        result = {}
        for threshold in (0,20,25,30,35,40,45,50):
            seq = row["clearance"]["peak_mm"]
            lengths = np.array([np.cumprod(np.asarray(v)>=threshold).sum() for v in seq])
            result[threshold] = dict(n=len(seq),powers=lengths.sum(),
                                     runs=(lengths[:,None]>=old.earlier.LEVELS).sum(axis=0))
        checks[mode] = result
    with (ROOT/"gap.json").open("x") as stream:
        json.dump(dict(weak=checks,cpu=process_time()-start),stream,indent=2,
                  allow_nan=False,default=lambda x:x.tolist())
        stream.write("\n")


if __name__=="__main__":
    main()
