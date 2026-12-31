"""CL2020. Matched causal histories, each offer starts from stationary Ready."""
from time import process_time
import numpy as np

from . import joint_reserve_trial as trial, joint_reserve_learn as learn
from .joint_reserve_trial import ROOT, live, archive


def play(spec,modes,reuse=None):
    import cv2
    cv2.setNumThreads(1)
    t0 = process_time()
    policy,wrong = learn.policy(),learn.policy(wrong=True)
    fixed = learn.sparse()
    games = {k:[] for k in modes}
    calls = 0
    for i,settings in enumerate(spec["params"]):
        actors = {k:live.prior.player("curve") for k in games}
        body = dict.fromkeys(actors)
        for key in games:
            games[key].append([])
        scene = int(spec["camera"][i])
        shifted = bool(spec["shifted"][i])
        for j,offer in enumerate(np.asarray(settings)):
            seed = scene+j
            cache = {}
            empty = None
            for k,actor in actors.items():
                w,state = actor.weights(),actor.estimate().values()
                chosen = wrong if k=="wrong" else policy
                choice = 0 if k=="prior" else chosen.choose(state,body[k])
                if k=="shoulder" and trial.baseline.motor.strength(state):
                    choice = -1
                if k=="sparse" and learn.public.motor.amplitude(state):
                    choice = fixed
                token = (choice,w.tobytes(),state.tobytes())
                if token not in cache:
                    if reuse is not None and k in ("prior","frozen"):
                        # Exact preceding memory state, command law and offer on the pilot.
                        old = reuse[k][i][j]
                        assert choice==0 and actor.save()==old["before"]
                        np.testing.assert_array_equal(state,old["state"])
                        row = {a:b for a,b in old.items() if a not in ("before","after")}
                        cache[token] = row,live.records.practice.read_public(row)
                    else:
                        if empty is None:
                            empty = live.render.empty(offer,seed,scene,shifted)
                        if choice<0:
                            cache[token] = trial.baseline.trial(offer,seed,scene,shifted,empty,w,state,
                                                               trial.baseline.motor.initial())
                        else:
                            gains = policy.actions[choice] if choice else None
                            cache[token] = trial.trial(offer,seed,scene,shifted,empty,w,state,
                                                       policy.centers,gains)
                        calls += 1
                row,record = cache[token]
                before = actor.save()
                current = body[k]
                if k!="frozen" and (k!="once" or not actor.count):
                    actor.update(record)
                    if current is None and actor.count>before["count"]:
                        body[k] = learn.public.anchor(record)
                games[k][-1].append(dict(row,before=before,after=actor.save(),
                                         body=current,choice=choice))
        if (i+1)%18==0 or i+1==len(spec["params"]):
            print(i+1,calls,round(process_time()-t0,1),flush=True)
    for k,series in games.items():
        rows = [r for g in series for r in g[1:]]
        x = archive.audit.summary(rows)
        print(k,x["n"],x["powers"],x["runs"],x["strict"],
              sum(r["choice"]!=0 for r in rows),flush=True)
    return dict(cpu=process_time()-t0,calls=calls,games=games)


def pilot():
    opened = archive.load(ROOT/"pilot.json.gz")
    result = play(opened["roster"],("prior","frozen","initial","once","wrong","sparse"),opened["games"])
    archive.save(ROOT/"association.json.gz",dict(result,roster=opened["roster"]))


if __name__=="__main__":
    pilot()
