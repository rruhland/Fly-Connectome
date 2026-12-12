"""Last physical interception attempt for short net clips and falling endline balls."""
from contextlib import contextmanager
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt467_defensive_reply as D

P = D.P


def beyond(p):
    """Continue a native downward edge separation where TT29's receive window stops."""
    a, f = p.arena, p.flight
    m, d = f.model, f.data
    mujoco.mj_resetData(m, d)
    d.qpos[:3], d.qvel[:3], d.qvel[3:] = a.ball, a.velocity, a.spin
    mujoco.mj_forward(m, d)
    touched = False
    rows = []
    for _ in range(round(.90/f.dt)):
        w = P._world_spin(d.qvel[3:], d.qpos[3:])
        P._air(d.xfrc_applied[1], d.qvel[:3], w)
        mujoco.mj_step(m, d)
        if d.qpos[2] < .45 or d.qpos[1] > 2.15:
            break
        if any(c.efc_address >= 0 and abs(c.frame[2]) > .55 and
               any(i in f.surface for i in c.geom) for c in d.contact):
            if d.qpos[1] < a.table_half_length-.03:
                break
            touched = True
        elif touched:
            rows.append([d.time, *d.qpos[:3], *d.qvel[:3], *P._world_spin(d.qvel[3:], d.qpos[3:])])
    return np.array(rows).reshape(-1, 10)


def last_attempt(p, previous):
    report = previous(p)
    if report['accepted'] or len(p.requests) < 2:
        return report
    a = p.arena
    if report['windows']:
        flight = p.flight.path(a.ball, a.velocity, a.spin, -1, bounced=a._received_bounce, horizon=.90)
        if not len(flight) or flight[0, 2] > .45:
            return report
        windows = D.ordinary.windows(flight, a.table_half_width, a.table_half_length)
        mode = 'short'
    else:
        if a._received_bounce:
            return report
        flight = beyond(p)
        valid = flight[(flight[:, 2] > a.table_half_length+.085) & (flight[:, 3] > .707) & (flight[:, 3] < .77)
                       & (flight[:, 0] > .15)]
        if not len(valid):
            return report
        windows = valid[np.linspace(0, len(valid)-1, min(12, len(valid))).round().astype(int)]
        mode = 'edge'

    # Preserve the request. Spread defensive proposals towards the center where
    # a flight from close to the net can still meet a timed receiving patch.
    old_options = D.options
    def spread(q, incoming, aim):
        target = aim.copy()
        target[0] *= .55
        return old_options(q, incoming, target)
    base_rank = D.loose._rank
    def rank(out, target, **kwargs):
        scores = base_rank(out, target, **kwargs)
        if mode == "edge":
            xyz, v, _ = out
            t = (xyz[:, 1]-a.table_half_length) / (-v[:, 1])
            at_edge = xyz[:, 2] + v[:, 2]*t - 4.91*t*t
            scores[(at_edge < .784) | (xyz[:, 2] < .72)] = np.inf
            scores += .3 * np.abs(v[:, 1] + 5.2)
        return scores
    with (patch.object(p.flight, 'path', lambda *args, **kwargs: flight),
          patch.object(D.ordinary, 'windows', lambda *args: windows),
          patch.object(D, "options", spread), patch.object(D.loose, "_rank", rank)):
        extra = previous(p)
    if extra['accepted']:
        return dict(extra, original=report, rescue_mode=mode)
    report['rescue'] = extra
    return report


@contextmanager
def enabled():
    previous = D.choose
    with patch.object(D, 'choose', lambda p: last_attempt(p, previous)):
        yield
