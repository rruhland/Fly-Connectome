"""CL2094. Freeze the development choice before two played-history checks."""
from pathlib import Path
import sys

from . import rally_contact94_study as study
from .rally_contact94_study import ROOT,trial,checked,score

PLAN = ROOT/"TRANSFER.md"
LOCK = ROOT/"lock.json"
TEST = ROOT/"matched.json.gz"
RESULT = ROOT/"matched.json"


def select(plain,measured):
    group = {**plain["groups"]["all"]["all"],**measured["groups"]["all"]["all"]}
    def key(k):
        data = group[k]
        return (len(data["overlap"]),-data["shift"]["net"],len(data["shift"]["displaced"]),
                -data["stable"],data["motion"]["measured"]["jerk"])
    return min(("small","large","protect","pace"),key=key)


def seal():
    from . import rally_contact94_diagnose as diagnostic
    files={PLAN,Path(__file__),Path(diagnostic.__file__)}
    choice=select(checked(score.DEVELOP,files),checked(study.RESULT,files))
    assert choice=="small"
    selected = {"carry":trial.STUDY[choice],"carry_fixed":trial.STUDY[choice]}
    trial.save(LOCK,files,choice=choice,roles=selected,panels=trial.TRANSFER)
    print(choice)


def run():
    files=set()
    lock = checked(LOCK,files)
    assert lock["choice"]==select(checked(score.DEVELOP,files),checked(study.RESULT,files))
    trial.run(lock["panels"],trial.DEV,lock["roles"],TEST,extra=files)


def reissue():
    from . import rally_contact94_reissue as replay
    replay.run(TEST,ROOT/"reissue-transfer.json",measured=False)


if __name__=="__main__":
    sys.setrecursionlimit(8500)
    if sys.argv[1]=="seal":
        seal()
    elif sys.argv[1]=="run":
        run()
    elif sys.argv[1]=="score":
        score.report(TEST,RESULT)
    elif sys.argv[1]=="reissue":
        reissue()
    else:
        raise ValueError(sys.argv[1])
