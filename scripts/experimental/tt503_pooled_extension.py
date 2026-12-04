"""Complete the unchanged pooled readout on the remaining 16 registered TT503 starts."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt503_factored_servo as original
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write


def main():
    root=original.ROOT/"pooled-extension"
    root.mkdir(exist_ok=True)
    plan=original.seal()
    first={}
    for role in ("residual","pooled","phased"):
        first[role]=[_read(original.ROOT/f"streak-{i:02d}-{role}.json.gz")["returns"] for i in range(8)]
    pins=[original.PLAN,original.WEIGHTS,Path(__file__)]
    declaration=dict(method="The original eight-start ablation raised the pooled median but added opening faults. "
                     "Freeze the same readout and score it on all remaining sixteen registered TT503 starts. "
                     "This extension was chosen after seeing the first eight. Report sixteen subsequent starts separately. "
                     "Original incumbent and phased results are never reselected or changed.",prior=first,indices=list(range(8,24)),
                     pins={str(f):_hash(f) for f in pins})
    f=root/"protocol.json"
    if f.exists() and _read(f)!=declaration:
        raise ValueError("Changed extension")
    _write(f,declaration)
    b=original.base
    native=original.incumbent.native
    match=original.incumbent.match
    b.source.motor.worker([1])
    source=b.seal()
    c=next(c for c in source["held"] if c["id"]==10151)
    def sentinel():
        with patch.object(b.source,"far",b.local.partner),patch.object(b.local.court.actor,"Player",b.Player):
            t=b.local.court.native(c,source["shots"]["10151"],"residual")["record"]
        old=_read(b.ROOT/"held-10151-residual.json.gz")
        if any(digest_json(t[k])!=digest_json(old[n]) for k,n in
               (("actions","commands"),("events","events"),("placements","placements"))):
            raise ValueError("Native reference failed")
    sentinel()
    for i in declaration["indices"]:
        dest=root/f"streak-{i:02d}-pooled.json.gz"
        d=_read(dest) if dest.exists() else dict(points=[],complete=False,plan=_hash(f))
        if d["plan"]!=_hash(f):
            raise ValueError("Changed enrolled stream")
        count=match.verify_stream(d,plan,i)
        while not d["complete"]:
            j=len(d["points"])
            card,shot=match.serve(plan,i,j)
            with patch.object(b.source,"far",b.local.partner),patch.object(b.local.court.actor,"Player",original.Player):
                g=b.local.court.native(card,shot,"pooled")["record"]
            tally=match.PointCounter(count)
            tally.observe(g["events"])
            score=tally.finish()
            if native.update_count(count,native.native_stats(g["events"]))["closing"]!=score["closing_count"]:
                raise ValueError("Counter mismatch")
            count=score["closing_count"]
            d["points"].append(dict(point_index=j,card=card,shot=shot,actions=g["actions"],placements=g["placements"],events=g["events"],**score))
            d.update(complete=score["reason"]=="arm_fault",returns=count)
            match.verify_stream(d,plan,i)
            _write(dest,d)
        print(i,count,flush=True)
    sentinel()
    a=[_read(root/f"streak-{i:02d}-pooled.json.gz")["returns"] for i in declaration["indices"]]
    _write(root/"results.json",dict(subsequent=a,median=float(np.median(a)),legal=sum(a),zeros=a.count(0)))


if __name__=="__main__":
    main()
