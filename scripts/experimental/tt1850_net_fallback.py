"""Opt-in TT1366 carriage defense for very short net deflections."""
from contextlib import contextmanager
from unittest.mock import patch
import mujoco
import numpy as np

from . import tt1810_net_cord as D

PROFILE = 'tt1850-short-net-fallback-v1'
spin = D.spin
check_game = spin.check_game


def short_net(p):
    """Forecast in the far partner's isolated native court, retaining slow clips."""
    a, f = p.arena, p.flight
    d, m = f.data, f.model
    mujoco.mj_resetData(m, d)
    d.qpos[:3], d.qvel[:3], d.qvel[3:] = a.ball, a.velocity, a.spin
    mujoco.mj_forward(m, d)
    net = m.geom('net').id
    for _ in range(round(1.8/f.dt)):
        w = D.plant._world_spin(d.qvel[3:], d.qpos[3:])
        D.plant._air(d.xfrc_applied[1], d.qvel[:3], w)
        mujoco.mj_step(m, d)
        if any(c.efc_address >= 0 and net in c.geom for c in d.contact):
            path = D.forecast(p)
            # Preserve ordinary replies. Only pursue deflections landing
            # inside the TT463 expanded search's minimum strike depth.
            if len(path) and 0 < path[0, 2] < .205:
                return path
            return None
        if d.qpos[1] > .10 or d.qpos[2] < .72 or d.qvel[1] <= 0:
            return None


@contextmanager
def enabled(arena):
    """Try once on the first empty planning stage of each earned approach."""
    with spin.enabled(arena) as p:
        original = p.advance
        tried = None

        def advance():
            nonlocal tried
            original()
            if (len(p.requests) < 2 or p.stroke is not None or p.plan_stage != 1
                    or p.requests[-1]['selected_index'] is not None or arena._last_hitter != 1
                    or p.reception != arena.contacts):
                return
            req = p.requests[-1]
            if tried is req:
                return
            tried = req
            path = short_net(p)
            if path is None:
                return
            note = dict(profile=PROFILE, first_post_bounce=path[0].tolist())
            with patch.object(D, 'forecast', lambda _: path):
                D.solve(p, note)
            req['net_fallback'] = note
            if p.stroke is not None:
                req.update(selected_index=2, selected_sector='net_cord',
                           selected_target=p.target.tolist(), commit_time_s=float(arena.data.time))

        with patch.object(p, 'advance', advance):
            yield p
