"""CL2011. Offline paired proxy camera, public observations and prior memory."""
from time import process_time

import numpy as np

from . import edge_return_live as live
from . import small_wave as motor
from .small_wave_diagnose import ROOT, SIGNS, audit, last, save
from .small_wave_practice import FIT, steering


def trial(p, seed, scene, shifted, empty, weights, state, change):
    if change is None:
        player = live.active.Session(weights, steering(), state, empty=empty)
    else:
        player = motor.Session(weights, steering(), state, change, empty=empty)
    player.vision = live.replay.Optics("paired")
    view = live.Camera(live.replay.view(seed, scene, shifted, "paired"), player)
    row, history, _ = live.s.run(p, player, view, details=True)
    trace = live.guard.Trace()
    for obs, request, receipt in history:
        trace.observe(obs, request, receipt)
    reading = trace.reading()
    row.pop("decision_ms")
    row.update(state=state.tolist(), reading=live.records.bank.pack(reading),
               late=bool(row["active"] and row["hits"] and row["start"]/30. >= row["hits"][0][3]))
    live.replay.verify(row)
    return row, reading


def history(p, scene, shifted, changes):
    agents = {k: live.prior.player("curve") for k in changes}
    games = {k: [] for k in agents}
    calls = 0
    for j, offer in enumerate(p):
        seed = scene+j
        empty = live.render.empty(offer, seed, scene, shifted)
        cache = {}
        for k, actor in agents.items():
            weights, state = actor.weights(), actor.estimate().values()
            change = changes[k] if motor.strength(state)>0. else None
            key = (weights.tobytes(), state.tobytes(), None if change is None else change.tobytes())
            if key not in cache:
                cache[key] = trial(offer, seed, scene, shifted, empty, weights, state, change)
                calls += 1
            row, record = cache[key]
            before = actor.save()
            if k!="frozen" and record is not None and (k!="once" or not actor.count):
                actor.update(record)
            games[k].append(dict(row, before=before, after=actor.save()))
    return games, calls


def roster(seed, count, offers, groups):
    raw = last.pilot.settings(seed, count, offers, groups)
    params = np.repeat(raw["params"], 3, axis=0)
    params[:,:,106] = np.tile(SIGNS, count)[:,None]
    return dict(seed=seed, params=params, groups=np.repeat(raw["groups"], 3),
                shifted=np.repeat(raw["shifted"], 3), camera=np.repeat(raw["camera"], 3))


def play(spec, modes):
    import cv2
    cv2.setNumThreads(1)
    t0 = process_time()
    with np.load(FIT) as data:
        learned = data["gains"]
    choices = dict(prior=None, initial=motor.initial(), learned=learned,
                   frozen=motor.initial(), once=motor.initial())
    changes = {k: choices[k] for k in modes}
    out = {k: [] for k in modes}
    calls = 0
    for i, settings in enumerate(spec["params"]):
        games, new = history(np.asarray(settings), int(spec["camera"][i]), bool(spec["shifted"][i]),
                             changes)
        calls += new
        for key in modes:
            out[key].append(games[key])
        if (i+1)%12==0 or i+1==len(spec["params"]):
            print("histories", i+1, "trials", calls, round(process_time()-t0, 1), flush=True)
    for key, games in out.items():
        for types in (("weak", "slow_weak"), ("other",)):
            selected = [g for g, name in zip(games,spec["groups"],strict=True)
                        if (name in ("weak","slow_weak"))==(types[0]=="weak")]
            if selected:
                s = audit.summary([r for g in selected for r in g[1:]])
                print(key, types[0], s["powers"], s["runs"], s["strict"], s["measured"], flush=True)
    return dict(games=out, calls=calls, cpu=process_time()-t0)


def pilot():
    groups = ("weak", "slow_weak", "weak", "slow_weak", "lively", "nonlinear", "quick")
    cases = roster(201112, 14, 4, groups)
    result = play(cases, ("prior", "initial", "learned"))
    save(ROOT/"pilot.json.gz", dict(result, roster=cases))


if __name__=="__main__":
    pilot()
