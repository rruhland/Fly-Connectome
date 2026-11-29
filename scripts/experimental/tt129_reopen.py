"""Use a verified model prediction error to reopen one earlier physical search."""

import argparse
from pathlib import Path

import numpy as np

from . import tt129_failed_context as tt
from .tt129_failure_report import brief
from .tt4_transfer_trial import _hash, _read, _write
from .tt48_contact_patch_report import replay

PLAN, OUT = tt.ROOT/"reopen-protocol.json", tt.ROOT/"reopen.json.gz"
CONFIDENT_SCALE = .30
CHALLENGES = (6500,7776)
MODES = ("reopen-local","reopen-arbitrary")


class Trigger:
    def __init__(self,keys,ordinal=0,arbitrary=2):
        self.keys=np.asarray(keys)
        self.ordinal=ordinal
        self.arbitrary=arbitrary

    def had_prediction_error(self,key):
        return bool(len(self.keys) and np.min(np.sqrt(np.mean((self.keys-key)**2,axis=1)))<=CONFIDENT_SCALE)


def seal():
    p=tt.preflight(); base=tt.stored(tt.REPEAT); late=tt.stored(tt.PRACTICE)
    if not late["complete"] or not base["complete"]:
        raise ValueError("Wait for the original sealed discovery")
    rng=np.random.default_rng(tt.SEED+1)
    roster=[]
    for i,c in enumerate(p["roster"]):
        k=c["card"]["id"]
        if k not in CHALLENGES: continue
        initial=base["rows"][i]
        if not initial["paired"]["stock"]["same_commands"] or any(x["first_pay"] for x in initial["arms"]["stock"]):
            raise ValueError("Expected real repeated scoreless stock context")
        evidence=[]
        for position,j in enumerate(late["rows"]):
            if j["id"]!=k:continue
            for m,r in j["arms"].items():
                s=r.get("first_confident_public_prediction")
                probe=r.get("exploration")
                if (not r["first_pay"] and s and s["votes"] and tt.incoming(initial["arms"]["stock"][0],r)
                        and (not probe or probe["tick"]>s["tick"])):
                    evidence.append(dict(position=position,arm=m,public=s))
        if not evidence:
            raise ValueError(f"No independently observed prior prediction error for {k}")
        roster.append(dict(case=i,id=k,source=evidence[0],nearby=c["nearby"],arbitrary=2,
                           reply_seeds=list(map(int,rng.integers(1,2**30,size=2)))))
    data=dict(parent=_hash(tt.PLAN),repeat=_hash(tt.REPEAT),late=_hash(tt.PRACTICE),roster=roster,
              scope="Independent extension after the late-gate hypothesis. Both modes get one earlier ordinary regulation-only search and identical joint-direction noise, with no copy of previous commands. The local actor opens only when an ordinary confident forecast falls in a verified earlier scoreless public camera/body context. The unconditioned control opens on its second plausible public decision, independent of rank or previous outcome. It gets the same candidate count and regulation confirmations. Retest on changed first aims only if at least one local physical first return appears after an exact repeated failure. No new full-course outcome.",
              radius=CONFIDENT_SCALE)
    if PLAN.exists() and _read(PLAN)!=data:
        raise ValueError("Changed reopening protocol")
    _write(PLAN,data)


def run():
    p=tt.preflight(); plan=_read(PLAN); first=tt.stored(tt.REPEAT)
    if any(plan[k]!=_hash(f) for k,f in [("parent",tt.PLAN),("repeat",tt.REPEAT),("late",tt.PRACTICE)]):
        raise ValueError("Changed source error evidence")
    data=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False)
    if data["protocol"]!=_hash(PLAN):raise ValueError("Changed preassigned paired trial")
    keys=[r["source"]["public"]["key"] for r in plan["roster"]]
    with tt.school.enabled(),tt.mpc.centered(p["roster"][0]["ready"]):
        runner=tt.Course(p)
        try:
            for h,stage in enumerate(("repeat","nearby")):
                if h and not any((r.get("measures",{}).get(MODES[0]) or {}).get("new_first_return") for r in data["rows"]):
                    break
                for i,item in enumerate(plan["roster"]):
                    ix=h*len(plan["roster"])+i
                    if ix>=len(data["rows"]):data["rows"].append(dict(id=item["id"],stage=stage,arms={}))
                    r=data["rows"][ix]
                    base=p["roster"][item["case"]]
                    saved=first["rows"][item["case"]]["arms"]["stock"][0]
                    card=dict(base["card"] if not h else item["nearby"], reply_seed=item["reply_seeds"][h])
                    for m in MODES if (i+h)%2==0 else reversed(MODES):
                        if m in r["arms"]:continue
                        trigger=Trigger(keys,ordinal=0,arbitrary=item["arbitrary"])
                        receipt=runner.play(base,m,tt.Book(),card,exposure=ix,reopen=trigger)
                        r["arms"][m]=receipt
                        _write(OUT,data)
                        tt.log(item["id"],m+"-"+stage,receipt)
                    a,b=(r["arms"][m] for m in MODES)
                    r["same_first"]=tt.incoming(a,b)
                    if not r["same_first"] or (not h and not tt.incoming(a,saved)):
                        raise ValueError("Paired reopening did not get the specified physical offer")
                    r["measures"]={m:brief(v,saved) for m,v in r["arms"].items()}
                    for s in r["measures"].values():
                        s["new_first_return"]=bool(s["first_pay"] and s["issued"] and s["changed_actions"] is not None)
                    _write(OUT,data)
            data["complete"]=True
            _write(OUT,data)
        finally:
            runner.close()


def verify():
    p=tt.preflight(); plan=_read(PLAN); d=_read(OUT)
    if not d["complete"]:raise ValueError("Incomplete reopening compare")
    with tt.school.enabled(cameras=False):
        for r in d["rows"]:
            arm=MODES[0]
            if not r["measures"][arm]["new_first_return"]:continue
            item=next(z for z in plan["roster"] if z["id"]==r["id"])
            h=int(r["stage"]=="nearby")
            base=p["roster"][item["case"]]
            card=dict(base["card"] if not h else item["nearby"], reply_seed=item["reply_seeds"][h])
            witness=replay(base["ready"],card,r["arms"][arm])
            _write(tt.ROOT/"reopen-replay.json",dict(id=r["id"],stage=r["stage"],witness=witness,source=_hash(OUT)))
            break


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("mode",choices=("seal","run","verify"))
    globals()[q.parse_args().mode]()
