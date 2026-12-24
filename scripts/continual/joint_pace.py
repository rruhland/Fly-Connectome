"""CL929. Learn the sustained approach rate from earlier optical packets."""
import numpy as np

from . import early_motion as vision, intercept_memory as memory
from .free_intercept import ramp


def approach(code, clock, lead):
    # During a four-cycle linear onset, two cycles of travel are lost.
    # The integral of the final switch contributes another four cycles.
    duration = max(1., clock+code[10]+lead-6.)
    return (code[:5]-4.*code[5:10])/duration


def predict(records, labels):
    practice, current, index = [], [], {}
    for r in records:
        key = np.array(r['key']) if r['key'] is not None else None
        uid = r['id'], r['leg']
        if r['panel']:
            histories = dict(carry=practice+current, fixed=practice, cold=current,
                             scrambled=practice+current, still=[])
            pred = {k: vision.predict(h, key, k == 'scrambled').tolist() for k, h in histories.items()}
            index[uid] = dict(r, pred=pred)
        if key is not None:
            # Post-cue write. Neither this label nor this lead is used for its prediction.
            b = labels[uid]
            y = approach(np.array(b['code']), 60*b['f'][2], r['lead'])
            (current if r['panel'] else practice).append((key, y))
    return index


def begin(rate, count, ref, limits):
    step, lo, hi = limits[:, :5]
    # Only a prefix is requested. Each increment is independent of future length.
    area = ramp(np.arange(count+1), 4.)
    path = np.clip(ref+area[:, None]*np.clip(rate, -.55*step, .55*step), lo, hi)
    increments = np.diff(path, axis=0)
    return increments/step, path[-1], increments[-1]


def finish(code, clock, old, ref, velocity, limits):
    """Blend rates over three controls and retain terminal position and velocity."""
    step, lo, hi = limits[:, :5]
    t = max(7., clock+code[10])
    v = code[5:10]
    u = (old+code[:5]-ref-4.*v-1.5*velocity)/(t-5.5)
    k = np.arange(47)
    a = ramp(k, 3.)
    b = ramp(k-t+6., 4.)
    c = ramp(k-t-1., 4.)
    path = ref+(k-a)[:, None]*velocity+(a-b)[:, None]*u+(b-c)[:, None]*v
    return np.clip(np.diff(np.clip(path, lo, hi), axis=0)/step, -.8, .8)


def direct(bank, f, old, ref, velocity, limits, revision):
    idx, w = memory.address(bank[0], f)
    code = w@bank[1][idx]
    tape = finish(code, 60*f[2], old, ref, velocity, limits)
    if revision['length'] <= 4 and revision['changed']:
        later = f+revision['gain']*(revision['weight']*np.array(revision['delta']))
        ids, weights = memory.address(bank[0], later)
        new = finish(weights@bank[1][ids], 60*later[2], old, ref, velocity, limits)
        k = 4
        new[k:2*k] += (new[:k]-tape[:k]).mean(0)
        new[:k] = tape[:k]
        tape = np.clip(new, -.8, .8)
    return tape
