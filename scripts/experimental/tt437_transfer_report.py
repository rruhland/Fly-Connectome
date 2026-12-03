"""Summarize every played point and verify the paired opponent assignments."""
from collections import Counter

import numpy as np

from . import tt437_terminal_learning as study
from . import tt437_transfer_confirmation as confirm
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def scores(rows):
    lengths = [r["own"] for r in rows]
    touch_faults = 0
    untouched = 0
    answers = 0
    measured = []
    for r in rows:
        offers = r["placements"]["delivered"]
        indices = {d["leg"] for d in offers}
        assert r["point"] and sum(bool(d["near_landed"]) for d in offers)==r["own"]
        for d in offers:
            if d["receive_line"]:
                measured.append(d["receive_line"]["xyz"])
            if d["near_landed"]:
                answers += d["leg"]+1 in indices
            elif d["near_contact"]:
                touch_faults += 1
            else:
                untouched += 1
    tube = np.array(measured)[:,[0,2]]
    return dict(assigned=len(rows),legal=sum(lengths),powered=int(answers),median=float(np.median(lengths)),
                zero=lengths.count(0),five=sum(x>=5 for x in lengths),ten=sum(x>=10 for x in lengths),peak=max(lengths),
                lengths=lengths,delivered=sum(r["far"] for r in rows),touched_faults=touch_faults,
                untouched=untouched,measured_receipts=len(measured),measured_xz_min=tube.min(0).tolist(),
                measured_xz_max=tube.max(0).tolist(),terminal_causes=dict(Counter(r["events"][-1]["reason"] for r in rows)))


def panel(deck,files):
    roles={key:_read(f) for key,f in files.items()}
    expected=[c["id"] for c in deck["assessment"]]
    assert all([r["id"] for r in rs]==expected for rs in roles.values())
    comparisons=[]
    for a,b in zip(roles["seed"],roles["learned"],strict=True):
        assert a["opening"]==b["opening"]
        changed=next((t for t,(x,y) in enumerate(zip(a["actions"],b["actions"])) if x!=y),None)
        activated=[(r["tick"],r["activated"]) for r in b["observations"] if r["activated"]]
        if not activated:
            assert digest_json(a["events"])==digest_json(b["events"]) and a["actions"]==b["actions"]
        comparisons.append(dict(id=a["id"],delta=b["own"]-a["own"],first_action_change=changed,
                                motor_selections=activated))
    return dict(roles={k:scores(v) for k,v in roles.items()},paired=comparisons,
                gains=sum(c["delta"]>0 for c in comparisons),losses=sum(c["delta"]<0 for c in comparisons),
                ties=sum(c["delta"]==0 for c in comparisons),
                assigned_model=_hash(study.ROOT/"model.json"),inputs={k:_hash(f) for k,f in files.items()})


def report():
    root=study.ROOT
    first=panel(_read(root/"protocol.json")["validation"],
                {r:root/f"panel-{r}.json.gz" for r in ("original","seed","learned")})
    results=dict(first_central=first)
    for regime,deck in confirm.enrollment()["decks"].items():
        files={r:confirm.ROOT/f"{regime}-{r}.json.gz" for r in ("seed","learned")}
        if all(f.exists() and len(_read(f))==len(deck["assessment"]) for f in files.values()):
            results[regime]=panel(deck,files)
    _write(root/"results.json",results)
    for key,p in results.items():
        print(key,[(r,v["legal"],v["median"],v["zero"],v["powered"]) for r,v in p["roles"].items()],
              "longer/shorter/equal",(p["gains"],p["losses"],p["ties"]))


if __name__=="__main__":
    report()
