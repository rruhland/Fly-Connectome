"""Replay the full-stock held points and measure which parts of the arm's reach paid."""
from argparse import ArgumentParser
from unittest.mock import patch

from . import tt258_receive_contract as witness, tt272_reachable_coverage as coverage
from . import tt412_combined_course as trial
from .tt4_transfer_trial import _hash, _read, _write


def verify(role):
    root = trial.ROOT / 'stock'
    tape = root / f'held-{role}.json.gz'
    output = root / f'{role}-native.json.gz'
    deck = trial.enroll()['decks']['stock']
    center = trial.lesson.center
    with (trial.course('stock'), center.speed.enabled(),
          patch.object(center.core, 'draw', center.central_draw)):
        games = witness.grade(tape, output, center.core.arena, lambda a: a.partner.atlas.screen,
                              roster=deck['assessment'], expected_draw=center.central_draw, receiving_goals=True)
    rows = _read(tape)['rows']
    ball_positions = []
    timed = touched = unknown = 0
    for game,row in zip(games,rows,strict=True):
        for actual,source in zip(game['offers'],row['placements']['delivered'],strict=True):
            if actual['leg']!=source['leg']:
                raise ValueError('Missing or reordered measured delivery')
            pos=None
            if actual['atlas_supported']:
                pos=actual['atlas_witness']['state'][1:4]
                timed+=1
            elif actual['touched']:
                pos=source['near_contact']['ball']
                touched+=1
            else:
                unknown+=1
            ball_positions.append((game['card']['id'],pos,actual['paid']))
    poses=coverage.calibration()
    grid=coverage.analyze(poses,ball_positions,coverage.GRIDS[0])
    _write(root/f'{role}-coverage.json',dict(replay_sha256=_hash(output),timed=timed,actual_touch=touched,
                                            unknown=unknown,grid=grid))
    print(role,'legal offers',len(ball_positions),'verified',timed+touched,
          'cells with offers and paid / supported', grid['offered'],grid['at_least_one_return'],grid['support'])


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('role',choices=trial.ROLES['stock'])
    verify(p.parse_args().role)
