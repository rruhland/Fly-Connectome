"""CL624. Change all strengths, group memberships, practice and test assignments."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import fresh_groups as launch, factor_recall as memory
from .fresh_groups import ROOT,ALLOCATION
from .factor_recall import job,cuts,worker,digest,ROLES
from .rolling_cuts import recorder

FIRST = ((0,2),(0,3),(1,4),(2,4))


def profiles(slot):
    x = np.array([-.27,.32,-.29,.33,-.31])
    if slot%2:
        x[1:4] *= -1
    a,c = 1.+x,1.-x
    mask = np.isin(np.arange(5),FIRST[slot])
    return a,c,np.ones(5),np.where(mask,a,c),np.where(mask,c,a)


def settings(slot,index):
    p = profiles(slot)
    return p[(index+slot)%2],p[-1]


def points(slot,files):
    paths = [ROOT/'online'/f for f in ('live-0.json.gz','replay-0.json')]
    files.update(paths+[Path(__file__),Path(launch.__file__),ALLOCATION])
    live,proof = [worker._read(p) for p in paths]
    assert all(digest(k)==v for z in (live,proof) for k,v in z['pins'].items())
    assert live['role']=='online' and len(live['games'])==24
    for i,(g,records) in enumerate(zip(live['games'],proof['proofs'],strict=True)):
        if i%4!=slot:
            continue
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        requests = iter(g['requests'])
        offset = prior = 0
        for p,record in zip(g['points'],records,strict=True):
            assert p['opening_count']==prior
            assert p['closing_count']==record['count']['closing']
            prior = p['closing_count']
            saved = {}
            for j in range(p['offers']):
                r = next(requests)
                local = dict(r,tick=r['tick']-offset)
                if 'recovery' in r:
                    local['recovery'] -= offset
                assert 0<local['tick']<len(p['actions']) and local['tick'] not in saved
                saved[local['tick']] = j,local
            if saved:
                yield i,p,saved
            offset += len(p['obs'])
        assert next(requests,None) is None and prior==g['returns']


def cases(slot,files):
    files.update((Path(__file__),Path(memory.__file__),Path(recorder.__file__)))
    openings = [row for row in cuts.cases(slot,files) if row[3]==0]
    assert len(openings)==6
    for i,item in enumerate(openings[1:5]):
        yield True,i,item
    with patch.multiple(recorder,points=points,ROOT=ROOT):
        for i,item in enumerate(recorder.cases(slot,files)):
            yield False,i,item


def actors(slot,practice,index,case,train,limits,bank):
    if not practice:
        return memory.actors(slot,practice,index,case,train,limits,bank)
    _,p,t,_,r,_ = case
    tape = cuts.command(train,p,t,r)
    return [job.Actor('practice',tape,limits,p['obs'][t+job.K][3],profiles(slot)[index])]


@contextmanager
def context():
    with memory.context(),patch.object(memory,'settings',settings),patch.multiple(
            job,ROOT=ROOT,cases=cases,actors=actors):
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    slot = int(sys.argv[1])
    if slot<4:
        with patch.multiple(recorder,ROOT=ROOT,points=points):
            recorder.capture(slot)
    else:
        with context():
            job.run(slot-4)
