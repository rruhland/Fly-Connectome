"""CL2094. Development of the public optical effect readout."""
from functools import partial
from pathlib import Path
import sys

from . import rally_contact94_effect as actor, rally_contact94_teacher as teacher
from . import rally_contact94_score as score
from .rally_contact94_score import ROOT,trial,checked

STUDY = ROOT/"effect.json.gz"
RESULT = ROOT/"effect.json"
ROLES = dict(protect=0.,pace=.65,protect_fixed=0.,pace_fixed=.65)


def ready(files):
    files.update([Path(__file__),Path(teacher.__file__)])
    checked(teacher.FIT,files)
    return partial(actor.Stroke,effects=actor.load(files))


def run():
    files = set()
    build = ready(files)
    trial.run(("next",),("earlier",),ROLES,STUDY,build,extra=files)


if __name__=="__main__":
    sys.setrecursionlimit(8500)
    if sys.argv[1]=="run":
        run()
    elif sys.argv[1]=="score":
        score.report(STUDY,RESULT)
    else:
        raise ValueError(sys.argv[1])
