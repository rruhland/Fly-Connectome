"""CL2021. Verify integrated movements from common histories through recovery."""
import sys
from . import rival_join as study, rival_guarded_score as score


def assess(r):
    d = r["data"]
    return dict(complete=d["complete"]==24, immediate=d["zeros"]<=1, median=d["median"]>=6,
                past_two=d["above_two"]>=19, clearance=not r["clearance"]["games_affected"],
                total=r["paired"]["settle"]["trim"]>0)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    if sys.argv[1]=="summary":
        score.finish(study,assess)
    else:
        score.run_panel(sys.argv[1],study)
