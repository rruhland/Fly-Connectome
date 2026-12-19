"""CL608. Change only the timing of two preparatory components."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import branch_posture as engine

ROOT = Path('artifacts/cl608_joint_lead')
ROLES = ('three','pan','roll','preview')
pose = engine.posture
act = engine.action
branch = engine.case


def target(role,bits,common,t,first):
    goal = pose(bits,'three',common)
    if role=='pan':
        goal[4] = common[4]
    if role=='roll':
        goal[0] = common[0]
    if role=='preview' and t<first-8:
        goal[[0,4]] = common[[0,4]]
    return goal


def case(a,guard,w,limits,old,checkpoint,r,p,start,archived):
    records = []
    def action(t,receipt,first,common,data,path,at,ref,limits):
        role,bits = data
        if t==start:
            records.append(dict(role=role,q=[],at=at))
        if first<=t<=at-1:
            records[-1]['q'].append(a.joints[:5].tolist())
        goal = target(role,bits,common,t,first)
        return act(t,receipt,first,common,goal,path,at,ref,limits)
    with patch.object(engine,'action',action):
        row = branch(a,guard,w,limits,old,checkpoint,r,p,start,archived)
    releases = [(role,trial) for role,entry in row['trials'].items() for trial in [entry['nominal'],*entry['shifts']]]
    for (role,b),record in zip(releases,records,strict=True):
        assert record['role']==role
        b['angles'] = record['q']
    return row


def run(slot):
    from . import shared_preparation as study
    source = study.cases
    write = study._write
    def subset(files):
        # engine.run uses a stride of two. Align this worker with its quarter.
        rows = list(source(files))[slot::4]
        return [None]*slot+[v for row in rows for v in (row,None)]
    def save(path,d):
        d['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = study.digest(__file__)
        write(path,d)
    with (patch.multiple(engine,ROOT=ROOT,ROLES=ROLES,case=case,posture=lambda bits,role,q:(role,bits)),
          patch.multiple(study,cases=subset,_write=save)):
        engine.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
