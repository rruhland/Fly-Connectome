"""Compare the direct late readout to each constituent on identical earned approaches."""
from pathlib import Path
from . import tt619_late_memory as T
from .tt4_transfer_trial import _read, _write, _hash


def report():
    p = T.check()
    rows = []
    for i,c in enumerate(p["cases"]):
        f = T.ROOT/f"trial-{i:02}.json.gz"
        q = _read(f)
        assert q["i"]==i and q["protocol"]==_hash(T.PLAN)
        v = q["roles"]
        assert all(x["ids"]==v["original"]["ids"] for x in v.values())
        assert v["original"]["legal"]==c["paid"]
        y = {r:int(x["legal"]) for r,x in v.items()}
        y["union"] = max(y[r] for r in T.ROLES[:3])
        rows.append(dict(i=i,id=c["id"],labels=y,source=_hash(f),ids=v["original"]["ids"],
                         cpu=q["prefix_s"]+sum(x["cpu"] for x in v.values())))
    counts = {}
    for r in rows[0]["labels"]:
        saved = [x["id"] for x in rows if x["labels"][r] and not x["labels"]["original"]]
        lost = [x["id"] for x in rows if not x["labels"][r] and x["labels"]["original"]]
        counts[r] = dict(saved=saved,lost=lost,passed=len(saved)>=4 and not lost)
    result = dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),rows=rows,counts=counts,
                  cpu=sum(x["cpu"] for x in rows))
    print(counts,result["cpu"])
    _write(T.ROOT/"summary.json",result)


if __name__=="__main__":
    report()
