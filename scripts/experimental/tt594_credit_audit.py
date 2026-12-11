"""Measure exploit choices caused by actual hit-only and miss-only online histories."""
from pathlib import Path

import numpy as np

from . import tt592_live_audit as physical
from . import tt594_live_credit as trial
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json


def main():
    s=trial.S
    bank=_read(s.BANK)
    history={k:[] for k in ("miss","paid")}
    details=[]
    usage={}
    for i in range(s.N):
        games={k:_read(trial.path(k,"live",i)) for k in history}
        games["reset"]=_read(s.output("live",i,"reset"))
        for k in history:
            game=games[k]
            physical.public_recheck(game)
            if game["starts"]!=digest_json(history[k]):
                raise ValueError("Wrong carried starting memory")
            usage.setdefault(k,dict(points=0,reused=0,visits=0,updates=0,native_fallback=0,cpu_s=0.))
            h=usage[k]
            h["points"]+=len(game["points"]);h["reused"]+=sum(game["reuse"]);h["native_fallback"]+=game["reuse"].count(False)
            h["updates"]+=len(game["updates"]);h["visits"]+=sum(q["settled"]is not None for q in game["points"])
            h["cpu_s"]+=game["run_cpu_s"]
            mine=s.first_act(game)
            if mine:
                for other in (["reset","paid"] if k=="miss" else ["reset"]):
                    alt=s.first_act(games[other])
                    q=physical.paired(other,alt,mine)
                    if not q or any(q["explored"]) or len(set(q["chosen"]))==1:
                        continue
                    j=q["point"]
                    if not all(x["events"]==y["events"] and x["actions"]==y["actions"]
                               for x,y in zip(game["points"][:j],games[other]["points"][:j],strict=True)):
                        continue
                    obs=np.asarray(mine[2]["public"])
                    actual,_=s.B.Memory(bank,history[k]).choose(obs,False,0.)
                    original,_=s.B.Memory(bank).choose(obs,False,0.)
                    if actual!=mine[2]["arm"]:
                        raise ValueError("Actual learned no-exploration decision was not reproduced from prior real feedback")
                    q.update(index=i,learner=k,other=other,closing=i>=s.N-s.LAST,history_size=len(history[k]),
                             changed_by_history=(actual!=original),rewards=[games[other]["returns"],game["returns"]])
                    details.append(q)
            for a in game["updates"]:
                if bool(a["legal"])!=(k=="paid"):
                    raise ValueError("Wrong source of credit")
            history[k].extend(game["updates"])
            if digest_json(history[k])!=game["end"]:
                raise ValueError("Wrong end memory")
    summary={}
    for k in history:
        for stage in ("all","closing"):
            r=[v for v in details if v["other"]=="reset" and v["learner"]==k and (stage=="all" or v["closing"]) and v["changed_by_history"]]
            summary[f"{k}-{stage}"]=dict(distinct_exploit=len(r),new_legal=sum(v["current"]==[False,True] for v in r),
                                          lost_legal=sum(v["current"]==[True,False] for v in r))
    _write(trial.ROOT/"matched-decisions.json",dict(summary=summary,details=details,usage=usage,source=_hash(Path(__file__))))
    print(summary,usage)


if __name__=="__main__":
    main()
