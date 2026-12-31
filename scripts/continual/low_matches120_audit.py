"""CL2120. Unchanged independent proof and fully keyed cut cache from CL2109."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import low_matches120 as app,rally_boundary109_audit as check
from .low_matches120 import ROOT,ROLES,N,PLAN

study=app.declared()


def verify(role,n=N):
    deps=check.src
    def src():
        return deps()|{Path(__file__),Path(app.low.__file__),app.LOCK,Path(app.earlier.__file__)}
    with patch.multiple(check,ROOT=ROOT,PLAN=PLAN,N=N,ROLES=ROLES,app=app,study=study,src=src):
        check.verify(role,n)


if __name__=="__main__":
    sys.setrecursionlimit(7900)
    verify(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else N)
