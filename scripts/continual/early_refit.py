"""CL1696. Start with a first-packet association, then fit from a moving reference."""
from pathlib import Path

import numpy as np

from . import rally_transfer as prior, split_pace as pace
from .rally_transfer import meeting

ROOT = Path('artifacts/cl1696_early_refit')
LOCK = 'e9dd248a26dfad4f7ba916a088d34e84a19301f72e1371599116db0a8c63b474'
ROLES = ('wait', 'frozen', 'rotated', 'carry')
SOURCE = ('original', 'full', 'scrambled', 'full')
OLD = (0, 2, 6)


def refit(f, start, code, rate, lead, budget, limits, arm, shift):
    before, q, v = pace.pace.begin(rate, lead, start, limits)
    if not np.any(rate):
        tape, detail = prior.refit(f, start, code, budget, limits, arm, shift)
        assert np.all(abs(tape[:, -lead:]) < 1e-12)
        return np.pad(tape[:, :-lead], ((0,0), (lead,0), (0,0))), detail
    # Give the solver the exact previous reference and increment. Its first
    # four slots model earlier commands. Only the following slots are issued.
    effective = limits[:, :5].copy()
    effective[0] = np.maximum(abs(v), budget)/.8
    virtual = f.copy()
    virtual[2] += meeting.PREFIX/60.
    prefix = np.zeros((meeting.PREFIX, 5))
    prefix[-1] = v/effective[0]
    preceding = q-v
    reached, vel = meeting.join(prefix, preceding, effective)
    np.testing.assert_allclose(reached, q, atol=1e-12, rtol=0)
    np.testing.assert_allclose(vel, v, atol=1e-12, rtol=0)
    translated = code.copy()
    translated[:5] += start-preceding
    codes, scores, radii = meeting.fit(virtual, preceding, effective, arm,
                                      shift, prefix, translated)
    ids = prior.shortlist(scores)
    raw = meeting.decode(codes[ids], 60*virtual[2], prefix, preceding, effective)
    after = raw[:, meeting.PREFIX:]*(effective[0]/limits[0, :5])
    tiled = np.repeat(before[None], len(ids), axis=0)
    tape = np.concatenate((tiled, after), axis=1)
    assert np.max(abs(tape)) <= .8+1e-12
    tape = np.clip(tape, -.8, .8)
    end = meeting.HORIZON
    if len(tape[0]) < end:
        tape = np.pad(tape, ((0,0), (0,end-len(tape[0])), (0,0)))
    assert np.all(abs(tape[:, end:]) < 1e-12)
    return tape[:, :end], [dict(setting=i, score=float(scores[i]),
                               radius=float(radii[i])) for i in ids]


def commands(fixed, memory, x, lead, f, start, revision, bank, budget, limits, arm, shift):
    rates = [pace.intent(hist, x, mode)
             for hist, mode in zip((fixed, fixed, fixed, memory), SOURCE, strict=True)]
    ordinary = [pace.commands(bank, f, start, limits, revision, lead, rate, mode)
                for rate, mode in zip(rates, SOURCE, strict=True)]
    batch = np.pad(ordinary, ((0,0), (0,meeting.HORIZON-len(ordinary[0])), (0,0)))
    info = pace.target.inputs(bank, arm, shift, f, start, limits)
    code = info[0]
    radius = float(np.linalg.norm(info[-1][0]))
    fits = []
    if radius > meeting.THRESHOLD:
        tapes = []
        for i, rate in enumerate(rates):
            tape, detail = refit(f, start, code, rate, lead, budget, limits, arm, shift)
            assert np.all(tape[:, :lead] == batch[i, :lead])
            fits.append(detail)
            tapes.append(tape)
        batch = np.concatenate((batch, *tapes))
    assert np.max(abs(batch)) <= .8
    # Append only after every command for this case has been computed.
    memory.append((x/pace.pace.vision.SCALE, pace.pace.approach(code, 60*f[2], lead)))
    return batch, np.asarray(rates), radius, fits
