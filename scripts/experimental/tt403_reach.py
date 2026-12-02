"""Replay the new mixed points and locate actual receipts in the fixed arm's calibrated reach."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing

from . import tt373_practiced_coverage as prior, tt403_direct_coverage as study
from .tt4_transfer_trial import _hash, _read, _write


def replay(role):
    law=study.LAW
    tape=study.ROOT/f'{role}.json.gz'
    data=_read(tape)
    if len(data['rows'])!=study.N:raise ValueError('All assigned points must finish')
    games=[]
    with (law.coach(law.draw,Counter()),law.h.old.base.native.driver.enabled(),
          law.low.base.native.centered(data['ready']),closing(law.OP.arena()) as arena):
        for card,row in zip(data['cards'],data['rows'],strict=True):
            game=prior.coverage.proof.proof_replay(arena,card,row)
            if game['score'] != [row['score']['learner'], row['score']['opponent']]:
                raise ValueError('Different native scoring in independent replay')
            games.append(game)
    _write(study.ROOT/f'{role}-physical.json.gz',dict(tape=_hash(tape),games=games,summary=prior.describe(games)))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('role',choices=('raw','relative'));replay(p.parse_args().role)
