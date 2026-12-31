"""CL1993. Confirm a fixed pair of players on unseen mixed launches."""
import json
from pathlib import Path
import sys

from . import rival_confirm as study, rival_settle_score as settlement
from .rival_settle_score import scoring,score,earlier,pins,cpu
from .rival_confirm import ROOT, ROLES, job, proof

OUT=ROOT/"summary.json"


def qualifies(ours,reference,delta):
    return (ours["median"]>reference["median"] and ours["zeros"]<=1 and
            ours["above_two"]>=reference["above_two"] and delta["trim"]>0)


def run():
    sys.setrecursionlimit(7700)
    t=cpu()
    from . import intercept_games as native
    files={Path(__file__),*[Path(m.__file__) for m in (settlement,scoring,score,score.stats,
           score.stats.audit,score.stats.audit.audit,score.stats.audit.timing,score.calibrate,
           proof,proof.witness,proof.witness.check,score.audit,native)]}
    series,metrics,costs={},{},{}
    with study.fixed(), native.context():
        deck,practice,m,locked=study.checked()
        files.update(map(Path,locked))
        for name in ROLES:
            games,cost=scoring.collect(name,deck,practice,m,locked,files)
            with job.guard.supported():
                row=metrics[name]=scoring.summary(games)
            series[name]=games
            costs[name]=cost
            print(name,row["scores"],row["median"],row["total"],row["branches"],flush=True)
    diff=settlement.effect(series["settle"],series["high"])
    ok=qualifies(metrics["settle"],metrics["high"],diff)
    print("replication",ok,{k:v for k,v in diff.items() if k!="rows"})
    with OUT.open("x") as f:
        json.dump(dict(confirmed=ok,data=metrics,costs=costs,pair=diff,cpu=cpu()-t,pins=pins(files)),
                  f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()
