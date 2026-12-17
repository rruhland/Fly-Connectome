"""CL428. Audit presentations where an unplayable feed precedes a first offer."""
from unittest.mock import patch
from pathlib import Path
from . import shared_frames as study
from .shared_frames import matched,ROOT,digest,_write

openings,match = matched.openings,matched.match


def first_offer(g):
    offset = 0
    for j,p in enumerate(g['points']):
        if p['offers']:
            first = dict(g['requests'][0],tick=g['requests'][0]['tick']-offset)
            assert 0<=first['tick']<len(p['obs'])
            return dict(g,points=g['points'][j:],requests=[first,*g['requests'][1:]])
        assert p['reason']=='no_playable_feed' and p['opening_count']==p['closing_count']==0
        offset += len(p['obs'])
    raise AssertionError('Missing playable offer')


def paired(a,b):
    for g,h in zip(a,b,strict=True):
        for p,q in zip(g['points'],h['points']):
            if p['offers'] or q['offers']:
                assert p['offers'] and q['offers']
                break
            for k in ('card','shot','actions','obs','rays','events','reason'):
                assert p[k]==q[k]
    return match(list(map(first_offer,a)),list(map(first_offer,b)))


def score():
    def save(path,d):
        d['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = digest(__file__)
        _write(path,d)
    with (study.context(),patch.object(study,'_write',save),
          patch.object(matched,'openings',lambda games:openings(list(map(first_offer,games)))),
          patch.object(matched,'match',paired)):
        study.score()


if __name__=='__main__':
    import sys
    sys.setrecursionlimit(6000)
    score()
