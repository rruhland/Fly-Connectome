"""Exchange only earned memories at the same later ball in two changed held games."""
from collections import deque
from copy import copy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt352_high_learning as h
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path("artifacts/tt361_exact_transfer")
PLAN=ROOT/"protocol.json"
BANK={"entry":h.SOURCE,"carried":h.tape("live")}
ARMS=("entry","carried")


def info(row,leg):
    offer=next((x for x in row["placements"]["delivered"] if x["leg"]==leg),None)
    if not offer:
        return dict(arrival=None,paid=False,touched=False,answered=False)
    return dict(arrival=arrival(row["events"],offer),paid=bool(offer["near_landed"]),
                touched=bool(offer["near_contact"]),
                at_contact=(offer["near_contact"] or {}).get("ball"),
                answered=bool(offer["near_landed"] and any(x["leg"]==leg+1 for x in row["placements"]["delivered"])))


def run():
    docs={k:h.finished(h.tape("ordinary-"+k),h.N) for k in ARMS}
    cards=docs["entry"]["cards"]
    if cards!=docs["carried"]["cards"]:raise ValueError("The held starts differ")
    lookup={k:{r["shot"]["id"]:r for r in d["rows"]} for k,d in docs.items()}
    ids=[c["id"] for c in cards]
    changes={i:lookup["carried"][i]["score"]["learner"]-lookup["entry"][i]["score"]["learner"] for i in ids}
    picked=(max(ids,key=changes.get),min(ids,key=changes.get))
    if picked!=(15745,6653):raise ValueError("The reported held gains and losses do not reproduce")
    cases=[]
    for ident in picked:
        leg=min(lookup[k][ident]["score"]["learner"] for k in ARMS)
        if leg<=0:raise ValueError("Requires an actual later receive")
        for k in ARMS:
            r=lookup[k][ident]
            if info(r,leg)["arrival"] is None:raise ValueError("Each original must have an actual same-rank receive")
            cases.append(dict(id=ident,source=k,other=next(x for x in ARMS if x!=k),leg=leg))
    files=[Path(__file__),h.PLAN,h.path_for("ordinary"),*(h.tape("ordinary-"+k) for k in ARMS),
           *BANK.values(),*(h.GAME.weights(f) for f in BANK.values())]
    plan=dict(cases=cases,changes=changes,inputs={str(f):_hash(f) for f in files},
              method="Retrospective causal test on largest gain and loss among six TT352 ordinary held points. Both source policies play from launch through the weaker full-game return count, then can use the OTHER acquired movement bank. Switch only at the next policy control after the actual previous legal score. Full points run to the original finish/cap. Compare same incoming physical return and sign-exact commanded prefix; never treat later diverged opportunities as paired.")
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and digest_json(_read(PLAN))!=digest_json(plan):raise ValueError("Changed diagnostic")
    _write(PLAN,plan)
    proto=_read(h.path_for("ordinary")); out=[]
    for case in cases:
        i,k,j,leg=(case[q] for q in ("id","source","other","leg"))
        f=ROOT/f"{i}-from-{k}.json.gz";deckfile=ROOT/f"{i}-plan.json"
        c=next(c for c in cards if c["id"]==i)
        deck=dict(proto,assessment=[c],shots={str(i):proto["shots"][str(i)]},diagnostic=_hash(PLAN))
        _write(deckfile,deck)
        source=lookup[k][i]
        if not f.exists():
            weights=h.load_rows(BANK[j]);target_digest=_read(BANK[j])["rows"][-1]["memory"]["after"]
            play=h.GAME.MP.play
            def swap(*args,**kw):
                a,model=args[0],args[10]
                step=model.step;exchange=a.exchange; tick=0;when=None
                alt=copy(model.priors);alt.online=deque(weights,maxlen=768)
                if hasattr(alt,"stamp"):alt.stamp=None
                if alt.digest()!=target_digest:raise ValueError("Loaded alternate motor memory differs")
                def action(*args,**kw):
                    if when is None:return step(*args,**kw)
                    with patch.object(model,"priors",alt):return step(*args,**kw)
                def advance(*args,**kw):
                    nonlocal when,tick
                    receipt=exchange(*args,**kw);tick+=1
                    if when is None and any(e["kind"]=="legal_return" and e["side"]==1 for e in receipt[-1]["events"]):
                        if h.old.base.native.audit(a.events,opening_side=1)["learner"]==leg:when=tick
                    return receipt
                with patch.object(a,"exchange",advance),patch.object(model,"step",action):
                    row=play(*args,**kw)
                if when is None or alt.digest()!=target_digest:raise ValueError("Missed switch or changed frozen bank")
                row["switch"]=dict(tick=when,digest=target_digest)
                return row
            with (patch.object(h.GAME,"checked",lambda:deck),patch.object(h.GAME,"CAP",deck["cap"]),
                  patch.object(h.GAME,"FORKS",()),patch.object(h.GAME.MP,"measured_launches",lambda _:{i:source["shot"]}),
                  patch.object(h.GAME.MP,"play",swap),h.old.base.native.driver.enabled()):
                h.GAME.evaluate(role="swap",plan=deckfile,path=f,source=BANK[k],draw_count=1,live=False)
        actual=_read(f)["rows"][0]; when=actual["switch"]["tick"]
        original_controls=np.asarray(source["actions"][:when],dtype=np.float64).tobytes()
        observed_controls=np.asarray(actual["actions"][:when],dtype=np.float64).tobytes()
        def prefix(r):return [e for e in r["events"] if e["time"]<=when*h.DT+1e-9]
        if (original_controls!=observed_controls or digest_json(prefix(source))!=digest_json(prefix(actual))
                or info(source,leg)["arrival"]!=info(actual,leg)["arrival"]):
            raise ValueError("No valid same-history counterfactual")
        change=next((u for u,(v,w) in enumerate(zip(actual["actions"],source["actions"])) if v!=w),None)
        rec=dict(**case,tape=_hash(f),switch=when,first_changed_control=change,
                 actual_incoming_exact=True,command_prefix_exact=True,physical_event_prefix_exact=True,
                 source_target=info(source,leg),alternate_target=info(actual,leg),
                 source_full=[source["score"][s] for s in ("learner","opponent")],
                 alternate_full=[actual["score"][s] for s in ("learner","opponent")])
        out.append(rec)
        _write(ROOT/"results.json",dict(plan=_hash(PLAN),cases=out,complete=len(out)==4))
        print(i,k,rec["source_full"],rec["alternate_full"],rec["source_target"]["paid"],rec["alternate_target"]["paid"],flush=True)


if __name__=="__main__":
    run()
