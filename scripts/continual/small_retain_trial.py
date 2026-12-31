"""CL2005. Offline simulation reads and completed public evidence only."""
import numpy as np

from . import edge_return_evidence as evidence
from . import small_excursion_trial as original
from . import small_retain as public

s, live, fit, c = original.s, original.live, original.fit, original.c


def issue(world, home, seed, scene, shifted, empty, weights, state):
    player = live.active.Session(weights, fit.work.steering(), state, empty=empty)
    player.vision = live.replay.Optics("paired")
    camera = live.Camera(live.replay.view(seed, scene, shifted, "paired"), player)
    data = world.start
    ref = home.copy()
    commands = np.zeros((1, s.STEPS, 5))
    enabled = np.zeros((1, s.STEPS), dtype=bool)
    trace = evidence.Trace()
    blocks = []
    for i in range(s.STEPS):
        frames = camera.step(data)
        q = home+np.rint(data[-1, c.Q])*s.session.TICK
        obs = s.stream.Observation(float(data[-1, c.TIME]), None, tuple(q), tuple(ref),
                                   tuple(home), None, camera.blade, frames, False, False, True)
        request, receipt = s.issue(player, obs)
        trace.observe(obs, request, receipt)
        ref = np.asarray(receipt.issued)
        commands[0, i] = np.rint((ref-home)/s.session.TICK)
        enabled[0, i] = request.enabled
        data = world.step(commands[:, i], dense=True)[0]
        blocks.append(data)
    dense = np.array(blocks)[None]
    extra = world.advance(np.repeat(commands[:, -1:], 15, axis=1))
    row, = s.audit.measured(dense, commands, enabled, extra)
    reading = trace.reading()
    row.update(command=commands[0].astype(int).tolist(), state=state.tolist(),
               angle=player.orientation.tilt if player.orientation.present else None,
               late=bool(row["active"] and row["hits"] and row["start"]/30. >= row["hits"][0][3]),
               reading=live.records.bank.pack(reading))
    live.replay.verify(row)
    return row, reading


def begin(player, source, method, calibration, wrong):
    body = wrong if source=="wrong" else calibration
    if source in ("prior", "stationary", "blind"):
        body = None
    return public.Memory(player, source, method, body)


def history(params, scene, shifted, modes, method, moved, calibration, wrong, lag=False):
    agents = {}
    for key in modes:
        source, _, rule = key.partition("_")
        agents[key] = begin(live.prior.player("curve"), source, rule or method, calibration, wrong)
    rows = {k:[] for k in modes}
    calls = 0
    for j, p in enumerate(params):
        seed = scene+j
        empty = live.render.empty(p, seed, scene, shifted)
        now = c.Court(p)
        alternate = c.Court(original.changed_response(p)) if lag and j else now
        cache = {}
        for k, actor in agents.items():
            calibrated = actor.source not in ("prior", "stationary")
            world = (alternate if j else moved) if calibrated else now
            weights, state = actor.read()
            key = (id(world), weights.tobytes(), state.tobytes())
            if key not in cache:
                cache[key] = issue(world.fork(), p[:5], seed, scene, shifted, empty, weights, state)
                calls += 1
            result, reading = cache[key]
            before = actor.motor.save()
            actor.complete(reading)
            after = actor.motor.save()
            rows[k].append(dict(result, before=before, after=after))
    return rows, calls
