"""CL1686. Keep one public movement by the precision of its motor response."""
import numpy as np

RULES = ('information', 'least', 'first', 'last', 'wrong')


def uncertainty(states):
    """Sum variances of the three joint-response scalars used for direct control."""
    p = states[..., 24:].reshape(*states.shape[:-1], 24, 24)
    return sum(p[..., i:i+3, i:i+3].sum(axis=(-1, -2)) for i in (0, 8, 16))


def replace(rule, stored, candidate):
    """Compare earlier and just-completed lessons. Never compare future offers."""
    if rule not in RULES:
        raise ValueError(rule)
    if candidate is None:
        return False
    if stored is None:
        return True
    if rule in ('information', 'wrong'):
        return candidate < stored
    if rule == 'least':
        return candidate > stored
    return rule == 'last'


def update(states, increments, encoders):
    """Apply the batched recursive least-squares lesson from one public trace.

    Commands and encoder values are both in degrees. Increment j is followed
    by encoder sample j+1. A final command without feedback gives no label.
    """
    n = len(states)
    if (states.shape != (n, 600) or encoders.shape != (n, increments.shape[1]+1, 3)
            or increments.shape != (n, increments.shape[1], 3)):
        raise ValueError('Unmatched commands and encoder feedback')
    out = states.copy()
    w = out[:, :24]
    p = out[:, 24:].reshape(n, 24, 24)
    taps = np.zeros((n, 3, 8))
    for du, change in zip(increments.transpose(1, 0, 2),
                          np.diff(encoders, axis=1).transpose(1, 0, 2), strict=True):
        taps[:, :, 1:] = taps[:, :, :-1].copy()
        taps[:, :, 0] = du
        if not taps.any():
            continue
        for joint in range(3):
            x = taps[:, joint]
            part = slice(joint*8, joint*8+8)
            gain = np.einsum('ijk,ik->ij', p[:, :, part], x)
            k = gain / (1 + (gain[:, part]*x).sum(1, keepdims=True))
            error = change[:, joint] - (w[:, part]*x).sum(1)
            w += k*error[:, None]
            p -= k[:, :, None]*gain[:, None, :]
    return out


def expand(incoming, posterior):
    """Bit j keeps this lesson if set. Lower bits are earlier decisions."""
    return np.concatenate((incoming, posterior))


def sequence(levels):
    """Gather the six chronological scores of each possible five-write history."""
    if not levels or any(len(level) != 1 << j for j, level in enumerate(levels)):
        raise ValueError('Incomplete binary tree')
    masks = np.arange(len(levels[-1]))
    return np.stack([np.asarray(level)[masks % len(level)] for level in levels], axis=1)


def limits(levels, baseline):
    """Independent upper bounds. A single witness need not realize all maxima."""
    scores = sequence(levels)
    first = (scores > 0) | (np.asarray(baseline) == 0)
    protected = first.all(1)
    repeat = (scores >= 2).sum(1)
    total = scores.sum(1)
    return dict(per_offer=scores.max(0).tolist(), minimum=scores.min(0).tolist(),
                max_hits=int(total.max()), max_repeat=int(repeat.max()),
                max_triple=int((scores >= 3).sum(1).max()),
                protected_paths=int(protected.sum()),
                protected_repeat=int(repeat[protected].max()) if protected.any() else None,
                protected_hits=int(total[protected].max()) if protected.any() else None,
                best_hit_masks=np.flatnonzero(total == total.max()).tolist(),
                best_repeat_masks=np.flatnonzero(repeat == repeat.max()).tolist())
