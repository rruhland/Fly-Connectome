"""CL2088. Hold coefficients and analysis fixed before one more historical panel."""
from pathlib import Path
import sys

from . import rally_serve88_score as score
from .rally_serve88_score import ROOT, INITIAL, CONFIRM, source, trial

LOCK = ROOT/"lock.json"
PREDICTION = ROOT/"CONFIRMATION.md"
PANEL = "confirmed"
DIRECTORY = "cl2077_rival_field"


def seal():
    files = {PREDICTION,Path(__file__)}
    observed = source.checked(INITIAL,files)
    assert observed["report"]["groups"]["all"]["n"] == 96
    assert observed["live"]["n"]==observed["report"]["groups"]["active"]["n"]
    source.checked(trial.deploy.MODEL,files)
    source.save(LOCK,files,panels=[PANEL],count=24)


def run(stage):
    files = set()
    receipt = source.checked(LOCK,files)
    assert receipt["panels"]==[PANEL] and receipt["count"]==24
    assert (ROOT.parent/DIRECTORY/"summary.json").is_file()
    source.PANELS[PANEL] = (DIRECTORY,"carry")

    if stage=="start":
        source.capture((PANEL,))
    elif stage=="rise":
        trial.pre.capture((PANEL,))
    elif stage=="match":
        trial.run((PANEL,),CONFIRM)
    elif stage=="score":
        score.confirm(LOCK)
    else:
        raise ValueError(stage)


if __name__=="__main__":
    sys.setrecursionlimit(8500)
    if sys.argv[1]=="seal":
        seal()
    else:
        run(sys.argv[1])
