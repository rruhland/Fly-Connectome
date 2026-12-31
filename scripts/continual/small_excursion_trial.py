"""CL2002. Reissue public simulated reads from the prepared actuator state."""
from dataclasses import replace

import numpy as np

from . import edge_return_live as live
from . import small_excursion_session as public
from . import small_excursion_fit as fit
from .small_excursion_setup import c, prepare
from .small_excursion_predict import INTERVALS

s = live.s


class Sensor(public.Session):
    """Optional fixed bias on the empty image's estimate, for scoring."""
    def initial(self, obs):
        reading = super().initial(obs)
        if self.bias and reading.present:
            return replace(reading, tilt=reading.tilt+self.bias)
        return reading


def calibrations(params, error):
    world, u, trace = prepare(params, fit.work.selected())
    q = np.pad(trace[:, :INTERVALS, 2:5], ((0, 0), (1, 0), (0, 0)))
    observed = np.rint(q+error)
    return world, observed, u[:, :INTERVALS, 1:4]


def changed_response(params):
    """First positive commands now see post-decrease responses on two axes."""
    p = np.array(params, copy=True)
    p[..., 168:184] = p[..., 144:160]
    return p


def run(world, home, seed, shifted, empty, weights, *, updating=None, bias=0., gate="paired"):
    """CL1958 issue/receipt loop. Input is an independent, pre-forked lane."""
    player = Sensor(weights, fit.work.steering(), empty=empty, updating=updating)
    player.bias = bias
    player.vision = live.replay.Optics(gate)
    camera = live.Camera(live.replay.view(seed, seed, shifted, gate), player)
    data = world.start
    ref = home.copy()
    commands = np.zeros((1, s.STEPS, 5))
    enabled = np.zeros((1, s.STEPS), dtype=bool)
    blocks = []
    for i in range(s.STEPS):
        frames = camera.step(data)
        q = home+np.rint(data[-1, c.Q])*s.session.TICK
        obs = s.stream.Observation(float(data[-1, c.TIME]), None, tuple(q), tuple(ref),
                                   tuple(home), None, camera.blade, frames, False, False, True)
        request, receipt = s.issue(player, obs)
        ref = np.asarray(receipt.issued)
        commands[0, i] = np.rint((ref-home)/s.session.TICK)
        enabled[0, i] = request.enabled
        data = world.step(commands[:, i], dense=True)[0]
        blocks.append(data)
    dense = np.array(blocks)[None]
    extra = world.advance(np.repeat(commands[:, -1:], 15, axis=1))
    row, = s.audit.measured(dense, commands, enabled, extra)
    row.update(command=commands[0].astype(int).tolist(), updated=player.changed,
               angle=player.orientation.tilt if player.orientation.present else None,
               late=bool(row["active"] and row["hits"] and row["start"]/30. >= row["hits"][0][3]))
    live.replay.verify(row)
    return row
