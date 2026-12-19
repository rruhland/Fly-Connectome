"""CL605. Give equally informed follow-through to four kinds of readiness."""
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
import sys
from . import ready_set,branch_posture as engine

ROOT = Path('artifacts/cl605_ready_motion')
FIT = ready_set.ROOT/'results.json'
ROLES = ('original','usual','low','frozen','first')
case = engine.case
act = engine.action


def evaluate(a,guard,w,limits,old,checkpoint,r,p,start,archived):
    model = json.loads(FIT.read_text())
    def action(t,receipt,first,common,role,path,at,ref,limits):
        decision = first if role=='first' else min(first+2,r['cue'])
        if t<receipt or (role=='usual' and t<decision):
            return np.asarray(p['actions'][t]),np.asarray(p['obs'][t+1][3])
        goal = np.asarray(model['low' if role=='low' else 'frozen'])
        return act(t,receipt,decision,common,goal,path,at,ref,limits)
    with patch.object(engine,'action',action):
        return case(a,guard,w,limits,old,checkpoint,r,p,start,archived)


def run(slot):
    from . import shared_preparation as study
    write = study._write
    def save(path,d):
        for f in (FIT,Path(__file__),Path(ready_set.__file__)):
            d['pins'][str(f)] = study.digest(f)
        write(path,d)
    with (patch.multiple(engine,ROOT=ROOT,ROLES=ROLES,case=evaluate,posture=lambda bits,role,q:role),
          patch.object(study,'_write',save)):
        engine.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
