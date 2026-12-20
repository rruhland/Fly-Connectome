"""CL687. Test if any post-contact observation could arrive in time."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import joint_lead as original
from .joint_lead import engine,pose,act,branch

ROOT = Path('artifacts/cl687_vision_deadline')
ROLES = ('three','preview','contact','pair','before')


def release(k,hit,first,receipt):
    t = dict(three=receipt,preview=first-8,contact=hit,pair=hit+2,before=hit-4)[k]
    return min(first,max(receipt,t))


def case(a,guard,w,limits,old,checkpoint,r,p,start,archived):
    # The label is released at the completed exchange that records contact.
    hit = max(e['step'] for e in p['events'] if e['kind']=='contact' and e['side']==-1 and e['step']<=r['first'])
    def action(t,receipt,first,common,data,path,at,ref,limits):
        k,bits = data
        goal = pose(bits,'three',common)
        if t<release(k,hit,first,receipt):
            goal[[0,4]] = common[[0,4]]
        return act(t,receipt,first,common,goal,path,at,ref,limits)
    with patch.object(engine,'action',action):
        row = branch(a,guard,w,limits,old,checkpoint,r,p,start,archived)
    assert row['receipt']<=hit<=row['first']
    row.update(hit=hit)
    return row


def run(i):
    from . import shared_preparation as study
    write = study._write
    def save(path,d):
        d['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = study.digest(__file__)
        write(path,d)
    with patch.multiple(original,ROOT=ROOT,ROLES=ROLES,case=case),patch.object(study,'_write',save):
        original.run(i)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
