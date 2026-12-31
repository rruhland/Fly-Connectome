"""CL2088. Reissue only changed openings on camera through one opponent reply."""
from copy import deepcopy
from pathlib import Path
from time import thread_time_ns
import sys
import numpy as np

from contextlib import contextmanager
from unittest.mock import patch
from . import rally_serve88_trial as trial
from .rally_serve88_trial import ROOT,deploy,live,source,history

OUTPUT = ROOT / "response.json.gz"


def execute(context, capture, models, skill, games, example, modules):
    job, settled, study, forks, w = modules
    panel, i = example["index"]
    source = games[i]
    p = next(x for x in source["points"] if x["offers"])
    a, res, env, roi, *_ = context
    camera, rig, stride, lo, hi = res
    ready = np.r_[p["obs"][0][3][:5], -.1]

    def build():
        ordinary = study.game.player(None, "carry")
        forks.restore(ordinary, games, i)
        cls = deploy.extend(live.prior.extend(settled.held.Controller))
        player = cls(ordinary, models, opening=skill.correction,serve=skill)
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
        if (count >= 2 and any(e["kind"]=="legal_return" and e["side"]==-1 for e in a.events[first:])) or done:
            break
    else:
        raise ValueError("Unresolved prefix")
    placements, events = deepcopy(a.point_placements()), list(a.events)
    digest = w.digest_json(events)
    start, cue = example["begin"], example["cue"]
    assert (actor.rising.onset, actor.rising.cue) == (example["onset"],cue)
    assert obs[:start+1] == p["obs"][:start+1] and actions[:start] == p["actions"][:start]
    assert actor.ordinary.requests[0]["choice"]["f"] == example["f"]
    delivered = placements["delivered"][0]
    original = p["placements"]["delivered"][0]
    for kind in ("far_contact", "near_bounce"):
        assert w.digest_json(delivered[kind]) == w.digest_json(original[kind])
    result = example["results"][example["roles"]["student"]]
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
    return dict(index=[panel, i], prior=prior, after=after, requests=actor.ordinary.requests,
                events=events, placements=placements, samples=actor.samples, trials=actor.trials,
                cost_ns=cost, obs=obs, actions=actions, digest=digest, done=done,
                returns=count-1, answered=bool(len(placements["delivered"])>1 and
                  placements["delivered"][1]["near_bounce"] is not None),
                prefix_checked=stop-start)



@contextmanager
def prepared(study):
    # Only the established bank and live player are needed for a prefix.
    # Do not ask the original game launcher for a roster.
    bank = (*trial.fit.archive.bank(),None)
    def build(role,earlier):
        return study.Rally(role,earlier,bank)
    with study.live.context(), patch.object(study.base,"Rally",build):
        yield


def run():
    from scripts.experimental import tt1188_switch_witness as w
    from . import rival_random as job, rival_settle as settled, intercept_games as study
    from . import recovery_forks as forks, rival_clearance as witness
    files = {Path(__file__),Path(witness.fast.__file__).with_suffix(".cpp")}
    data = source.checked(trial.RESULT,files)
    files.update(Path(m.__file__) for m in (job, job.game, job.guard, job.field, settled,
                                            study, forks, w, witness.fast))
    files.update(job.earlier.resolve())
    skill = deploy.load(files)
    models = settled.held.library(files, "settle")
    ready = source.read("earlier",0,files)["ready"]
    rows = []
    with (patch.object(study,"context",lambda:prepared(study)), witness.fast.enabled() as counts,
          job.field.court(ready) as (env,capture),job.guard.supported() as missing):
        for panel in source.PANELS:
            games = [source.read(panel,i,files)["game"] for i in range(24)]
            for example in data["rows"]:
                if example["index"][0] != panel or example["onset"] is None:
                    continue
                dest = ROOT / ("observed-%s-%d.json.gz" % tuple(example["index"]))
                if not dest.exists():
                    t = history.cpu()
                    row = execute(env,capture,models,skill,games,example,
                                  (job,settled,study,forks,w))
                    source.save(dest,files,record=row,elapsed=history.cpu()-t)
                receipt = history.read(dest)
                assert receipt["pins"] == history.pins(files)
                row = receipt["record"]
                rows.append(dict(path=str(dest), index=row["index"], returns=row["returns"],
                                 elapsed=receipt["elapsed"], answered=row["answered"]))
                print(row["index"],row["returns"],row["answered"],row["after"]["n"],
                      round(history.cpu(),2),flush=True)
        files.update(Path(r["path"]) for r in rows)
        source.save(OUTPUT,files,rows=rows,unsupported=missing,counts=dict(counts))


if __name__=="__main__":
    sys.setrecursionlimit(8500)
    run()
