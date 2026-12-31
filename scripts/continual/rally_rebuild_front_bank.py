"""CL1964. Practice the opposite-face drive on historical optical cues."""
from pathlib import Path
import json
import numpy as np

from . import rally_rebuild_front_fit as teacher
from .rally_rebuild_front_fit import ROOT, SHIFT, PLAN, LOCK, read, pins, cpu
from .rally_rebuild_teacher import PRACTICE, CUTS

BANK = ROOT/'bank.npz'
META = ROOT/'practice.json'


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    assert pins([PLAN])[str(PLAN)] == LOCK and not BANK.exists() and not META.exists()
    limits = np.asarray(read(CUTS)['limits'])
    arm = body.Arm()
    shift = np.load(SHIFT)['shift']
    examples = []
    for g in read(PRACTICE)['games']:
        obs = g['points'][0]['obs']
        for r in g['requests'][1:]:
            t = r['tick']
            f = r['choice']['f']
            if f[1] <= 1.15:
                continue
            credit = next(k for k in range(t, 0, -1) if obs[k][0])
            first = next(k for k in range(credit, t+1) if obs[k][1] and obs[k][1][4] < -.85)
            examples.append((f, t-first, t-credit, obs[t][3]))
    keys = np.array([e[0] for e in examples])
    home = np.asarray(examples[0][3])
    assert all(np.array_equal(e[3], home) for e in examples)
    sight, receipt = np.median([e[1:3] for e in examples], axis=0)
    rng = np.random.default_rng(1964)
    sample = np.repeat(keys, 28, axis=0)
    sample += rng.normal(size=sample.shape)*[.06, .038, .024, .14, .15, .23]
    sample[::28] = keys
    sample = np.vstack((sample, sample*[-1, 1, 1, -1, 1, 1]))
    sample = sample[(abs(sample[:, 0]) > .02) & (abs(sample[:, 0]) < .44)]
    codes = np.vstack([teacher.fit(arm, shift, home, limits, s, np.full(len(s), sight), np.full(len(s), receipt))
                       for s in np.array_split(sample, 16)])
    # A common shoulder speed before sight from the integrated travel of all demonstrations.
    speeds = (codes[:, 1]-4.*codes[:, 6]-home[1])/(sample[:, 2]*60.+codes[:, 10]+receipt-5.)
    speed = np.median(speeds)
    with BANK.open('xb') as stream:
        np.savez_compressed(stream, keys=sample, codes=codes, speed=speed)
    files = [PLAN, Path(__file__), body.MODEL, body.__file__, SHIFT, teacher.__file__, PRACTICE, CUTS, BANK]
    info = dict(examples=len(keys), n=len(sample), sight=sight, receipt=receipt, speed=speed,
                pins=pins(files), cpu=cpu())
    META.write_text(json.dumps(info, indent=2)+'\n')
    print(len(sample), sight, receipt, speed, cpu())


if __name__ == '__main__':
    run()
