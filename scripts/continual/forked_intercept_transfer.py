"""CL1912. A small change to each requested target, with the practice memory fixed."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import forked_intercept_exchange as game
from .forked_intercept_exchange import ROOT, native, capture, cpu, pins, digest, read, study

PLAN = ROOT/'TRANSFER.md'
LOCK = '7eec96d10c56c36124a418105f748199fec94a0e09a0f4b682b373a283fa7b98'
OUT = ROOT/'transfer.json.gz'


def shift(draw, j, requests):
    def adjusted(card, leg, *args, **kwargs):
        target = draw(card, leg, *args, **kwargs)
        if leg != j:
            return target
        new = list(target)
        new[0] = float(new[0]-np.sign(new[0])*.020)
        requests.append([target, new])
        return new
    return adjusted


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from . import intercept_games as motor
    assert not OUT.exists() and digest(PLAN) == LOCK
    files = {PLAN, Path(__file__), game.OUT}
    prior, items = game.practice(files)
    bank = game.lessons(prior, items)
    ready = read(native.source.smooth.GAME)['ready']
    stock = motor.game.game.cap.opening
    rows = []
    with motor.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([2])
        a, res = env.S.M.WORLD[0]
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        with patch.object(w.N, 'S', far), w.N.course(a), env.S.C.NEAR.local.partner.enabled([]):
            for case, pair, _ in items:
                for alt in (False, True):
                    j = case[1]
                    draw = capture.alternate(far.Q.S.draw, j) if alt else far.Q.S.draw
                    requests = []
                    with patch.object(far.Q.S, 'draw', shift(draw, j, requests)):
                        r = game.replay(a, res, env, roi, far, ready, case, bank, np.array(prior['limits']), False)
                    r.update(alternate=alt, requests=requests)
                    rows.append(r)
                    print(r['i'], alt, r['branch'], r['read'], r['award'], len(requests), cpu(), flush=True)
    study.save(OUT, dict(rows=rows, pins=pins(files), cpu=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
