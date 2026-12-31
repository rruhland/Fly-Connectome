"""Separate expected loss of vision from an unanticipated hold at a receipt."""
import json
from pathlib import Path
from time import process_time

from . import clock_power132_risk as physical,keep_motion135_audit as prior
from .keep_motion135_audit import delivery,trial,times,ROOT

DETAIL=ROOT/"receipt-stops.json.gz"
OUT=ROOT/"receipts.json"


def study():
    t=process_time()
    files={Path(__file__),Path(prior.__file__),Path(physical.__file__)}
    aggregates={}
    all_records={}
    for name in ("ordinary","higher","delayed","change"):
        cases={key:[] for key in ("carry","old")}
        table=[]
        for i in range(times.COUNTS[name]):
            p,_,cfg=times.room(name,i)
            path=trial.path(name,i)
            files.add(path)
            d=delivery.read(path)
            assert d["earlier"]==times.materials()[-1]
            for j,offer in enumerate(d["trials"]):
                paired={}
                for key in cases:
                    row=offer["paths"][offer["roles"][key]["index"]]
                    z=physical.receipts(p[j],cfg[j],row)
                    paired[key]=z.tolist()
                    if len(z):
                        cases[key].append(z)
                table.append(dict(i=i,j=j,records=paired))
        all_records[name]=table
        result={k:physical.report(rows) for k,rows in cases.items()}
        aggregates[name]=result
        print(name,[(z["receipts"],round(z["worst"]["first"][0],2),
                    round(z["last"]["first"][0],2)) for z in result.values()],flush=True)
    delivery.store(DETAIL,dict(records=all_records,fields=physical.HEADER,pins=delivery.pins(files)))
    files.add(DETAIL)
    with OUT.open("x") as f:
        json.dump(dict(comparisons=aggregates,pins=delivery.pins(files),cpu=process_time()-t),
                   f,indent=2,allow_nan=False)
        f.write("\n")


def join():
    files={Path(__file__)}
    stats=prior.earlier.replay.read_json(prior.OUT,files)
    stats.pop("pins")
    data=prior.earlier.replay.read_json(OUT,files)
    stats["cpu"]+=data["cpu"]
    with (ROOT/"report.json").open("x") as f:
        json.dump(dict(**stats,receipts=data["comparisons"],pins=delivery.pins(files)),f,
                   allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    study()
    join()
