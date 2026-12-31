"""CL1974. Collect the early public camera while replaying the original CL1102 arm."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import rally_extension_challenge as dev, rally_extension_live as player
from .rally_extension_court import ROOT, source, read, pins, cpu, store

PLAN = ROOT/'CONFIRM.md'
LOCK = '7a1d6768fe657b7c4e3b4de8e64d182e75004f3b06108a72f028badf0b0c76c0'
HISTORY = source.HISTORY[1102]
IMAGES = ROOT/'camera_1102.json.gz'
STATES = ROOT/'positions_1102.npz'


def required():
    assert pins([PLAN])[str(PLAN)] == LOCK
    pairs = [line.split('|')[1:3] for line in PLAN.read_text().splitlines()
             if line.startswith(('| scripts/', '| artifacts/'))]
    expected = {path.strip(): digest.strip() for path, digest in pairs}
    assert len(expected) == 6 and pins(expected) == expected
    files = {Path(p) for p in expected} | dev.required() | {Path(__file__), PLAN}
    player.load(files)
    return files


def games():
    d = read(HISTORY)
    assert pins(d['pins']) == d['pins'] and d['role'] == 'original'
    assert len(d['games']) == 24
    return d['games']


def run():
    import cv2
    cv2.setNumThreads(1)
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt1432_long_cut as long
    from scripts.experimental.tt4_transfer_trial import _read
    from . import offer_capture as cap, rival_rgb_capture as lens
    files = required()
    assert not STATES.exists() and not IMAGES.exists()
    stand = cap.game.cap.opening.live.base.stand
    plan = w.G.S.C.NEAR.source.PLAN
    files.update([plan, *[Path(m.__file__) for m in (w, w.W, w.N, w.G.S.C.speed, far, long,
                 long.P.cache, long.P.V, cap, stand, cap.game.cap.opening, lens, lens.rival_rgb)]])
    records, states = [], []
    with (stand.arena_context(), w.G.S.C.speed.fast_court(), w.W.court(_read(plan)['ready']) as (a, _),
          patch.object(w.N, 'S', far), w.N.course(a), w.G.S.C.NEAR.local.partner.enabled([])):
        cap.game.cap.opening.geometry(a.model, 'stock')
        a.max_steps = 1000000
        hand = long.P.T.motor('prior')
        original = a.exchange
        with lens.lens(a) as capture:
            for i, game in enumerate(games()):
                p, = game['points']
                requests = game['requests']
                targets, observe, views = {}, set(), {}
                for j in range(1, len(requests)):
                    start = requests[j-1]['recovery']+4
                    end = requests[j]['tick']
                    assert start+4 < end
                    targets[start] = (j, 0)
                    targets[end] = (j, 1)
                    observe.update(range(start, start+3))
                assert len(targets) == 2*(len(requests)-1)
                t, last = 0, None

                def tap(*args, **kwargs):
                    nonlocal t, last
                    if t in targets:
                        ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                        args0 = (np.zeros_like(hand.actor.gain), a.joints.copy(), last, ref, hand.limits[0])
                        cut = long.P.cache._Cut.capture(a, args0)
                        np.testing.assert_array_equal(a.joints[:5], p['obs'][t][2][:5])
                        np.testing.assert_allclose(ref[:5], p['obs'][t][3][:5], atol=1.e-10, rtol=0.)
                        states.append(dict(index=[i, *targets.pop(t)], state=cut.state, received=cut.received,
                                           q=a.joints.copy(), prev=last, ref=ref,
                                           latch=long.P.V.table_contact(p['events'], t)))
                    if t in observe and t % 2 == 0:
                        views[t] = lens.rival_rgb.inclination(capture())
                    last = a.joints.copy()
                    t += 1
                    return original(*args, **kwargs)

                with patch.object(a, 'exchange', tap):
                    audit = w.replay(a, p, p['opening_count'])
                assert not targets
                records.append(dict(i=i, audit=audit, views=sorted(views.items())))
                print(i, len(views), len(states), round(cpu(), 2), flush=True)
    with STATES.open('xb') as stream:
        np.savez_compressed(stream, **{k:np.stack([r[k] for r in states]) for k in states[0]})
    files.add(STATES)
    store(IMAGES, files, records=records, n=len(states))


if __name__ == '__main__':
    sys.setrecursionlimit(7000)
    run()
