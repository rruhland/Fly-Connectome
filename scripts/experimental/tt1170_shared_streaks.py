"""Fresh TT478 arm-return streaks with the 134-degree shared RGB player."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1126_wrist_fresh as allocator, tt1150_shared_player as shared
from . import tt1054_wrist_streaks as race
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

J, B, H, W, C = shared.J, shared.B, shared.H, shared.W, shared.C
ROOT = Path('artifacts/tt1170_shared_streaks')
PLAN = ROOT/'protocol.json'
N, SEED = 8, 11701212
VIEWS = ('wrist', 'hybrid')


def design(allocation=None):
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    if allocation is None:
        with patch.multiple(allocator, ROOT=ROOT, SEED=SEED, N=N):
            allocation = allocator.allocate()
    deck, count, registry = allocation
    _write(ROOT/'sources.json.gz', registry)
    hashes = set(deck['fingerprints'].values())
    assert len(hashes) == N+16 and len(deck['assessment']) == N
    for plan in (C.source.PLAN, race.PLAN, allocator.PLAN):
        assert not hashes.intersection(_read(plan)['deck']['fingerprints'].values())
    assert all(v['exposure'] == ('compact' if i%2 == 0 else 'lateral')
               for i, v in enumerate(deck['assessment']))
    files = [Path(m.__file__) for m in (allocator, C.source.J.F.F.A.roster, shared, shared.api,
             shared.api.so101_online, shared.api.observations, shared.api.eye, J, B, H, H.B,
             J.G, C, race.match, race, C.source, C.board)]
    files += [Path(__file__), ROOT/'sources.json.gz', J.FIT, C.OPTIC, shared.api.so101_online.DEFAULT,
              shared.PLAN, J.PLAN, H.pilot.ROOT/'summary.json', race.PLAN, allocator.PLAN, C.source.PLAN]
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(PLAN, dict(deck=deck, allocator_files=count, seed=SEED, pins=pins,
          feed_sha256=_hash(race.match.motor.G.FEEDS), views=VIEWS,
          method='Eight fresh TT478 measured assignments from the TT1126 registry. '
          'Same TT1057 corrected neck, supports, 134 degree gripper camera and TT1110 '
          'eight-prefix learned orientation as TT1150. Freeze optical calibration. '
          'Identical CameraPlayer table motor checkpoints, carry independently per view. '
          'One wrist image or left and wrist, synchronized 30 Hz native RGB and '
          '60 Hz encoders and control, public outcomes. TT462 count. No credit for '
          'the opening serve or missed feeds. Continue after partner miss. End '
          'only on actual received arm fault. No cap or changes between starts.',
          stop='Separately for each view, stop after four if at least three zeros '
          'or median below two. Otherwise complete all eight. Replay all completed '
          'streaks independently. Include jaw and nonadjacent CAD on the longest '
          'streak of each view, first occurrence in a tie. Small development panel.'))
    print('sealed', count, _hash(PLAN), flush=True)


def checked():
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    assert _hash(race.match.motor.G.FEEDS) == p['feed_sha256']
    return p


def stop(scores):
    return len(scores) >= 4 and (scores[:4].count(0) >= 3 or median(scores[:4]) < 2)


def path(view, i):
    return ROOT/f'{view}-{i:02}.json.gz'


def point(venue, player, deck, i, j, count):
    a, renderer, _, _, _, (stride, low, high) = venue
    card, shot = race.match.serve(deck, i, j)
    player.begin('table')
    a.launch(shot, card=card)
    a.partner.reset(seed=card['seed'])
    ref = np.asarray(_read(C.S.C.NEAR.source.PLAN)['ready'])
    counter = race.match.PointCounter(count)
    rgb, actions = sha256(), []
    for t in range(a.max_steps):
        frames = None
        if t%2 == 0:
            frames = C.capture(renderer) if player.left is not None else dict(wrist=a.render_wrist())
            for v in frames.values():
                rgb.update(v.tobytes())
        u = player.step(frames, a.joints.copy(), ref)
        actions.append(u.tolist())
        end, cap, info = C.O.advance(a, u)
        assert not cap
        ref = np.clip(ref + stride*u, low, high)
        counter.observe(info['events'])
        for event in info['events']:
            if event['kind'] == 'legal_return':
                player.on_return(int(event['side']))
                if event['side'] == 1 and counter.count > count and counter.count%10 == 0:
                    print(i, j, 'playing', counter.count, flush=True)
        if end:
            break
    paid = counter.finish()
    if paid['reason'] == 'arm_fault':
        player.on_arm_failure()
    assert not player.table.waiting
    return dict(card=card, shot=shot, point_index=j, actions=actions, events=list(a.events),
                placements=digest_json(a.point_placements()), rgb=rgb.hexdigest(), **paid)


def check_game(d, deck, view, i, before):
    assert d['protocol'] == _hash(PLAN) and d['complete']
    assert d['index'] == i and d['role'] == view and d['before'] == digest_json(before)
    assert d['fit'] == _hash(J.FIT) and d['end']['prior'] == before['prior']
    assert d['end']['bounce'] == before['bounce']
    assert d['end']['table']['rule'] == before['table']['rule']
    assert race.match.verify_stream(d, deck, i) == d['returns']


def play(view, venue, player, make, deck):
    scores = []
    _write(ROOT/f'{view}-start.json', player.checkpoint())
    for i in range(N):
        if stop(scores):
            break
        f = path(view, i)
        before = player.checkpoint()
        if f.exists():
            d = _read(f)
            check_game(d, deck, view, i, before)
            player = make(d['end'])
        else:
            start = process_time()
            d = dict(protocol=_hash(PLAN), index=i, role=view, points=[], returns=0,
                     before=digest_json(before), complete=False, fit=_hash(J.FIT))
            while not d['complete']:
                with C.S.C.NEAR.local.partner.enabled([]):
                    row = point(venue, player, deck, i, len(d['points']), d['returns'])
                d['points'].append(row)
                d.update(complete=row['reason']=='arm_fault', returns=row['closing_count'])
            assert player.calibration.checkpoint() == _read(J.FIT)
            d.update(end=player.checkpoint(), cpu=process_time()-start)
            check_game(d, deck, view, i, before)
            _write(f, d)
        scores.append(d['returns'])
        print(view, i, 'complete', scores, round(d['cpu'], 2), flush=True)
    print(view, 'stopped' if stop(scores) else 'finished', scores, flush=True)


def run(core, views):
    deck = checked()['deck']
    with (J.G.longer_neck(), patch.object(B.board, 'drawing', H.B.drawing),
          B.env(core) as (venue, hardware), B.board.builder(B.SPEC)):
        assert hardware == _read(H.pilot.ROOT/'summary.json')['hardware']
        venue[0].max_steps = 1000000
        rig = venue[3]
        for view in views:
            w = shared.D.make_world('geared', view=view)
            try:
                shared.U.configure(w, venue)
                def make(checkpoint=None):
                    return shared.api.CameraPlayer(H.initial(rig.wrist), w.limits, W.CENTER, W.RISE,
                        left=rig.fixed['left'] if view=='hybrid' else None, checkpoint=checkpoint)
                play(view, venue, make(), make, deck)
            finally:
                w.close()


def completed(view):
    deck = checked()['deck']
    state = _read(ROOT/f'{view}-start.json')
    assert state['table'] == _read(shared.api.so101_online.DEFAULT)
    games = []
    for i in range(N):
        if stop([d['returns'] for d in games]):
            assert not any(path(view, k).exists() for k in range(i, N))
            break
        game = _read(path(view, i))
        check_game(game, deck, view, i, state)
        state = game['end']
        games.append(game)
    return games


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=('design', 'run'))
    parser.add_argument('--core', type=int, default=3)
    parser.add_argument('--views', nargs='+', choices=VIEWS, default=VIEWS)
    args = parser.parse_args()
    design() if args.stage == 'design' else run(args.core, args.views)
