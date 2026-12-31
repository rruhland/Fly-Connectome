"""CL1984. Frozen comparison on the combined arm's own altered states."""
from pathlib import Path
from . import rival_rise_native as study

PLAN=study.ROOT/"TRANSFER.md"
OUT=study.ROOT/"transfer.json.gz"
ROLES=study.ROLES[:3]+[("local","delay",1.)]


if __name__=="__main__":
    study.run((1979,),ROLES,OUT,(Path(__file__),PLAN,study.PILOT))
