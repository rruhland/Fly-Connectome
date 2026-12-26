"""CL1228. Physical intervention for training only. No CL1227 data."""
from contextlib import contextmanager
from functools import lru_cache
import json
from pathlib import Path
import sys
from unittest.mock import patch
from . import response_return as prior,cycle_reach
from .response_return import play,desk,camera_carry,player,changing_clock,HEIGHTS

ROOT = Path('artifacts/cl1228_motion_lessons')
SOURCE = ROOT.parent/'cl1224_paired_reach/results.json'
ROLES = ('medium','high')


def path(g):
    return ROOT/f'part-{g}.json.gz'


@lru_cache
def teachers():
    d = json.loads(SOURCE.read_text())
    patterns,labels = cycle_reach.patterns()
    assert list(map(list,labels))==d['patterns']
    selected = {}
    for level in (.66,.76):
        rows = [r for r in d['rows'] if r['level']==level]
        def ratings(r):
            ranks = [0]*len(patterns)
            for score,indices in enumerate(r.get('choices',[]),1):
                for i in indices:
                    ranks[i] = score
            return ranks
        matrix = [ratings(r) for r in rows]
        shared = [sum(c*c for c in col) for col in zip(*matrix)]
        for r,rank in zip(rows,matrix,strict=True):
            best = max(range(len(rank)),key=lambda i:(rank[i],labels[i][-1],shared[i]))
            selected[r['seed'],level] = best,patterns[best]
    return selected


class Memory(prior.Memory):
    def __init__(self,role):
        super().__init__(role)
        self.level = .66 if role=='medium' else .76


@contextmanager
def setup(g):
    with prior.setup(g,False):
        inner = play.episode
        current = None
        def create(role):
            nonlocal current
            current = Memory(role)
            return current
        def offers(group):
            for (key,level,angle,j),*rest in prior.offers(group,False):
                yield ((key,current.level if level is not None else None,angle,j),*rest)
        @contextmanager
        def episode(engine,g,item,last,learner):
            (key,level,angle,j),*rest = item
            idx,changes = teachers()[key['seed'],learner.level] if level is not None else (None,[])
            assert level is None or level==learner.level
            def send(header,sample):
                if header and not header.get('pause'):
                    header = dict(header,training=changes)
                return engine(header,sample)
            with inner(send,g,item,last,learner) as output:
                output[0]['teacher'] = idx
                yield output
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=create,offers=offers,SCRIPT='motion_lessons',episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
