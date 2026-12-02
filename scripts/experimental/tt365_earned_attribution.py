"""Test whether a saved ball needs newly rewarded motion, its pairing, or only eviction."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt320_low_memory_interference as factor
from . import tt362_practice_attribution as comparison
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path("artifacts/tt365_earned_attribution")
PLAN=ROOT/"protocol.json"
h=comparison.prior.h
replay=comparison.replay


def controls(course):
    old=h.load_rows(h.SOURCE)
    new=h.load_rows(course)
    facts=_read(course)
    amount=sum(r["planner"].get("credited_fragments",0) for r in facts["rows"])
    if (facts["carry_sha256"]!=_hash(h.SOURCE) or not 0<amount<len(old) or len(new)!=len(old)
            or not all(factor.row_equal(a,b) for a,b in zip(old[amount:],new[:-amount],strict=True))):
        raise ValueError("No demonstrated FIFO split")
    with np.load(h.GAME.weights(course)) as w:serial=int(w["serial"])
    earned=new[-amount:]
    # Displace each newly earned action by a fixed offset, keeping its sensory slot
    # and slot tag. The action pool, buffer size and order of query keys are unchanged.
    shift=max(1,amount//2)
    unpaired=[(state,earned[(i+shift)%amount][1],tag) for i,(state,action,tag) in enumerate(earned)]
    diff=sum(not np.array_equal(a[1],b[1]) for a,b in zip(earned,unpaired,strict=True))
    return serial,amount,diff,{"eviction_only":new[:-amount],"unpaired_actions":new[:-amount]+unpaired}


def run():
    prior=_read(comparison.PLAN)
    saved=_read(comparison.ROOT/"results.json")
    if not saved["complete"]:raise ValueError("Earlier matched results incomplete")
    courses={15745:h.tape("live"),6653:comparison.BANKS["ordinary_practice_fifo"]}
    inputs=[Path(__file__),comparison.PLAN,comparison.ROOT/"results.json",h.SOURCE,*courses.values(),
            *(h.GAME.weights(x) for x in [h.SOURCE,*courses.values()]),Path(replay.__file__)]
    plan=dict(inputs={str(f):_hash(f) for f in inputs},cases=prior["cases"],trained_source={str(k):str(f) for k,f in courses.items()},
              design="Two known mutually complementary rescues. Same source camera/encoder controller through the actual last paid stroke, then switch to two counterfactual frozen banks. Eviction-only keeps exactly the same ordered old survivors and none of the new rows; unpaired actions same actual postcourse capacity, query contexts, tags and complete earned action multiset but rotates the new actions by floor(n/2) slots. No outcome-driven permutation choice. All unchanged arrivals, misses and powered answers retained. Rejecting one shuffle does not demonstrate all shuffles fail.")
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and _read(PLAN)!=plan:raise ValueError("Changed controls")
    _write(PLAN,plan)
    all_rows=[];split={}
    for case in plan["cases"]:
        ident=case["release"]; serial,n,diff,variants=controls(courses[ident])
        split[ident]=dict(earned=n,old_remaining=768-n,changed_new_actions=diff)
        banks={}
        for role,rows in variants.items():
            f=ROOT/f"{ident}-{role}.json.gz"; agent=factor.bank(rows,serial)
            if not f.exists():
                sha=h.GAME.COURSE.save(agent,h.GAME.weights(f))
                _write(f,dict(checkpoint_sha256=sha,rows=[dict(memory=dict(after=agent.priors.digest()))],
                              source=_hash(courses[ident]),counterfactual=role))
            if _read(f)["rows"][-1]["memory"]["after"]!=agent.priors.digest() or _read(f)["checkpoint_sha256"]!=_hash(h.GAME.weights(f)):
                raise ValueError("Counterfactual bank digest changed")
            banks[role]=f
        with patch.object(replay,"ROOT",ROOT),patch.object(replay,"PLAN",PLAN),patch.object(replay,"BANK",banks):
            for role in variants:
                q=replay.branch(case,role)
                if not q["exact_prev_award"] or not q["exact_target"]:raise ValueError("Physical context changed")
                all_rows.append(q)
                _write(ROOT/"results.json",dict(protocol=_hash(PLAN),splits=split,rows=all_rows,complete=len(all_rows)==4))
                print(ident,role,q["paid"],q["powered_answer"],q["changed_command_ticks"],flush=True)


if __name__=="__main__":
    run()
