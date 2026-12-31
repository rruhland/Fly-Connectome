"""CL2101. Preserve the inherited violation. Freeze the exact proposals for diagnosis."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import rally_pressure01_transfer as job,rally_pressure01_load as load
from .rally_pressure01_transfer import ROOT,LOCK,checked,save,score,stage

PLAN=ROOT/"DIAGNOSTIC.md"
OTHER=ROOT/"transfer-load.json.gz"


def diagnostic():
    files=job.components()|{PLAN,Path(__file__)}
    result=checked(ROOT/"development.json",files)
    receipt=checked(ROOT/"reissue-development.json",files)
    loadout=checked(load.PILOT,files)
    main=result["groups"]["all"]["all"]["carry"]
    prior=result["groups"]["all"]["all"]["archive"]
    changed=result["groups"]["all"]["changed"]["carry"]
    assert main["overlap"]==prior["overlap"]==[["reuse",22,0,9]]
    assert not changed["overlap"] and not main["shift"]["displaced"]
    assert sum(v["windows"] for v in receipt["checks"])==main["n"]
    active=score.group(loadout["rows"],"paid")
    assert active["shift"]["net"]>=3 and not active["shift"]["displaced"] and not active["overlap"]
    assert not any("cl2095_" in str(p) for p in files)
    save(LOCK,files,roles=job.ROLES,panels=stage.LATER,load="paid",diagnosis=True,
         inherited=prior["overlap"],admit=False)
    print("diagnostic lock",active["shift"],flush=True)


def additional():
    lock=checked(LOCK,set())
    assert lock["diagnosis"] and lock["load"]=="paid"
    with patch.object(stage,"DEV",stage.LATER),patch.object(load,"PILOT",OTHER),patch.object(load,"PLAN",LOCK):
        load.run()


if __name__=="__main__":
    sys.setrecursionlimit(8500)
    if sys.argv[1]=="lock":
        diagnostic()
    elif sys.argv[1]=="additional":
        additional()
    else:
        raise ValueError(sys.argv[1])
