"""CL2024. Reissue locked movements with fresh public cameras on archived starts."""
from copy import deepcopy
from pathlib import Path
from time import thread_time_ns
import sys
import numpy as np

from . import rival_open_check as matched
from .rival_open_check import ROOT, live, base

OUTPUT = ROOT / "response.json.gz"


def execute(context, capture, models, direction, games, example, modules):
    job, settled, study, forks, w = modules
    panel, i = example["index"]
    source = games[i]
    p = next(x for x in source["points"] if x["offers"])
    assert p["point_index"] == 0
    a, res, env, roi, *_ = context
    camera, rig, stride, lo, hi = res
    ready = np.r_[p["obs"][0][3][:5], -.1]

    def build():
        ordinary = study.game.player(None, "carry")
        forks.restore(ordinary, games, i)
        cls = settled.held.Controller if panel in (1987, 1993) else job.Ordinary
        player = live.extend(cls)(ordinary, models, opening=direction)
        player.begin((-1, 1)[i % 2])
        player.point()
        return player

    def launch():
        a.launch(p["shot"], card=p["card"])
        a.partner.reset(seed=p["card"]["seed"])

    launch()
    actor = build()
    prior = job.state(actor.ordinary)
    observer = roi.observer(rig, a.control_dt, False, camera)
    attached = job.game.View(actor, capture)
    actions, obs, cost = [], [], []
    ref = ready.copy()
    receipt, count = False, 0
    for t in range(600):
        q = a.joints.copy()
        _, x, *_ = observer.step(t, camera, q)
        x = None if x is None else x.tolist()
        before = thread_time_ns()
        u = np.r_[attached.step(receipt, x, q, ref), 0.]
        cost.append(thread_time_ns() - before)
        assert np.max(np.abs(u)) <= .8
        obs.append([receipt, x, q[:5].tolist(), ref[:5].tolist()])
        actions.append(u.tolist())
        ref = np.clip(ref + stride * u, lo, hi)
        first = len(a.events)
        _, _, done, limit, _ = a.exchange(u, env.S.MP.FAR_COMMAND)
        assert not limit
        receipt = any(e["kind"] == "legal_return" and e["side"] == 1 for e in a.events[first:])
        count += int(receipt)
        if count == 3 or done:
            break
    else:
        raise ValueError("Unresolved prefix")
    placements, events = deepcopy(a.point_placements()), list(a.events)
    digest = w.digest_json(events)
    start, cue = example["start"], example["cue"]
    assert (actor.first_offer.onset, actor.first_offer.cue) == (start, cue)
    assert obs[:start+1] == p["obs"][:start+1] and actions[:start] == p["actions"][:start]
    assert actor.ordinary.requests[0]["choice"]["f"] == example["f"]
    delivered = placements["delivered"][0]
    original = p["placements"]["delivered"][0]
    for kind in ("far_contact", "near_bounce"):
        assert w.digest_json(delivered[kind]) == w.digest_json(original[kind])
    result = example["results"]["learned"]
    assert delivered["near_landed"] == result["grades"][0]["win"] == (count >= 2)
    stop = min(cue+46, actor.ordinary.requests[0].get("recovery", len(actions)))
    issued = np.array(result["pre"] + result["tape"])
    if delivered["near_contact"]:
        stop = min(stop, delivered["near_contact"]["step"])
    np.testing.assert_allclose(issued[:stop-start], np.asarray(actions)[start:stop, :5], atol=1e-8, rtol=0.)
    after = job.state(actor.ordinary)
    # Independently reconstruct every command and update from the public history only.
    check = build()
    transcript = dict(samples=actor.samples, points=[dict(obs=obs, actions=actions)],
                      requests=actor.ordinary.requests, trials=actor.trials)
    job.game.issue(check, transcript)
    assert job.state(check.ordinary) == after
    n = sum("later" in r["revision"] for r in actor.ordinary.requests)
    assert after["n"] == prior["n"] + n
    check.begin(1)
    assert job.state(check.ordinary) == after
    # Independent native reissue, without sensor or policy calls.
    launch()
    for j, u in enumerate(actions):
        _, _, end, limit, _ = a.exchange(np.asarray(u), env.S.MP.FAR_COMMAND)
        assert not limit and end == (done and j == len(actions)-1)
    assert digest == w.digest_json(a.events)
    assert w.digest_json(placements) == w.digest_json(a.point_placements())
    return dict(index=[panel, i], prior=prior, after=after, requests=actor.ordinary.requests,
                events=events, placements=placements, samples=actor.samples, trials=actor.trials,
                cost_ns=cost, obs=obs, actions=actions, digest=digest, done=done,
                returns=count-1, previous=min(2, source["returns"]), prefix_checked=stop-start)


def run():
    from scripts.experimental import tt1188_switch_witness as w
    from . import rival_random as job, rival_settle as settled, intercept_games as study
    from . import recovery_forks as forks, rally_rebuild_pilot as save
    data = base.read(matched.RESULT)
    assert data["pins"] == save.pins(data["pins"])
    files = {matched.RESULT, *map(Path, data["pins"]), Path(__file__), Path(matched.__file__)}
    files.update(Path(m.__file__) for m in (job, job.game, job.guard, job.field, settled, study, forks, w))
    files.update(job.earlier.resolve())
    direction = live.load(files)
    models = settled.held.library(files, "settle")
    ready = job.read(settled.ROOT/"settle-0.json.gz")["ready"]
    paths = matched.trial.capture
    rows = []
    with job.field.court(ready) as (env, capture), job.guard.supported() as missing:
        for panel in (1993, 1987, 930, 914):
            games = list(paths.games(panel, files))
            for example in data["rows"]:
                if example["index"][0] != panel:
                    continue
                dest = ROOT / ("prefix-%d-%d.json.gz" % tuple(example["index"]))
                if not dest.exists():
                    t = save.cpu()
                    row = execute(env, capture, models, direction, games, example,
                                  (job, settled, study, forks, w))
                    save.store(dest, files, record=row, elapsed=save.cpu()-t)
                receipt = base.read(dest)
                assert receipt["pins"] == save.pins(files)
                row = receipt["record"]
                rows.append(dict(path=str(dest), index=row["index"], returns=row["returns"],
                                 elapsed=receipt["elapsed"], previous=row["previous"]))
                print(row["index"], row["returns"], row["previous"], row["after"]["n"],
                      round(save.cpu(), 2), flush=True)
        files.update(Path(r["path"]) for r in rows)
        save.store(OUTPUT, files, rows=rows, unsupported=missing)


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    run()
