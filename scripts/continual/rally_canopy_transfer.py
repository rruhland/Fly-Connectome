"""CL1969. Compare the locked primary motion and its controls on CL914."""
from pathlib import Path
import sys

import numpy as np

from . import rally_canopy_calibrate as fit
from .rally_canopy_calibrate import ROOT, pins, read, player, study

PLAN = ROOT/'TRANSFER.md'
LOCK = 'e2faffeba7f7ec92a6687d2eadc3b40df1c9ead93b9b65e04858e5c8a1ac282a'
OUT = ROOT/'transfer.json.gz'


def required():
    assert pins([PLAN])[str(PLAN)] == LOCK
    pairs = [line.split('|')[1:3] for line in PLAN.read_text().splitlines()
             if line.startswith(('| scripts/', '| artifacts/'))]
    expected = {path.strip(): digest.strip() for path, digest in pairs}
    assert len(expected) == 7 and pins(expected) == expected
    return {Path(p) for p in expected}


def comparisons(model):
    produce = fit.pilot(model)
    incoming = fit.practice(read(study.PRACTICE)['games'])
    def plans(m, p, img, limits, params, bank, ready, base):
        tapes, details = produce(m, p, img, limits, params, bank, ready, base)
        ball = player.predict(params[1]['ball'], img, False)
        details['ball_guess'] = ball.tolist() if ball is not None else None
        for name, hint in (('ball', ball), ('always', [0., 1.2])):
            tapes[name] = base
            if hint is not None and hint[1] > 1.16:
                tapes[name], _, record = player.actions(p, img, limits, incoming, (*bank, name), ready,
                                                         np.asarray(m['f']), base[-46:], hint,
                                                         False, fit.Shared)
                details[name] = record
        return tapes, details
    return plans


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    files = required() | fit.files() | {Path(__file__), fit.PLAN}
    bank = fit.parameters()
    study.execute(914, OUT, PLAN, bank, files, comparisons(bank), fit.check, skip=False)
