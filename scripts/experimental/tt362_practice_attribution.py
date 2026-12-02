"""Test equal-course memories on the exact ordinary arrivals isolated by TT361."""
from pathlib import Path
from unittest.mock import patch

from . import tt336_exact_later_repertoire as replay
from . import tt361_exact_transfer as prior
from . import tt360_high_vs_ordinary as control
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path("artifacts/tt362_practice_attribution")
PLAN=ROOT/"protocol.json"
BANKS={"ordinary_practice_fifo":control.tape("ordinary-train"),
       "high_practice_selective":Path("artifacts/tt356_surprise_insert/live.json.gz")}


def run():
    control.verify_role("ordinary-train")
    for f in BANKS.values():
        d=_read(f)
        if len(d["rows"])!=6 or d["checkpoint_sha256"]!=_hash(replay.t.weights(f)):
            raise ValueError("Six completed games and their actual acquired model are required")
    result=_read(prior.ROOT/"results.json")
    if not result["complete"]:raise ValueError("Incomplete existing exact comparison")
    cases=[];pins=[prior.ROOT/"results.json",*BANKS.values(),*(replay.t.weights(f) for f in BANKS.values()),
                   Path(__file__),Path(replay.__file__),control.PLAN]
    for i,source in ((15745,"entry"),(6653,"carried")):
        old=next(r for r in result["cases"] if r["id"]==i and r["source"]==source)
        tape=prior.h.tape("ordinary-"+source)
        _,r,c=replay.archived(tape,i)
        leg=old["leg"]
        pins.extend([tape,prior.BANK[source]])
        cases.append(dict(release=i,leg=leg,source=str(tape),ancestor=str(prior.BANK[source]),
                          shot=r["shot"],card=c,class_="previously measured later miss",cap=2*(leg+1)+1,
                          expect=old["source_target"]["arrival"]))
    dataset=dict(inputs={str(f):_hash(f) for f in pins},cases=cases,bank_sources={k:str(f) for k,f in BANKS.items()},
                 purpose="Known-case mechanism test. Compare six ordinary-only FIFO games and six high-variety selective-insertion games against TT361's entrance and six high-variety FIFO. Every arm acts from exactly its original source through the previous own score. Switch only the alternate movement bank. Stop after a true powered far answer or the natural fault; no new fresh effectiveness claim.")
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and _read(PLAN)!=dataset:raise ValueError("Source or case changed")
    _write(PLAN,dataset)
    outcomes=[]
    with patch.object(replay,"PLAN",PLAN),patch.object(replay,"ROOT",ROOT),patch.object(replay,"BANK",BANKS):
        for c in cases:
            for name in BANKS:
                got=replay.branch(c,name)
                if not got["exact_target"] or not got["exact_prev_award"]:
                    raise ValueError("Physically different encounter")
                outcomes.append(got)
                _write(ROOT/"results.json",dict(plan=_hash(PLAN),rows=outcomes,complete=len(outcomes)==4))
                print(c["release"],name,got["paid"],got["powered_answer"],got["changed_command_ticks"],flush=True)


if __name__=="__main__":
    run()
