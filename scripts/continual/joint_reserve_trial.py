"""CL2020. Paired responsive public proxy observations and isolated feedback."""
from time import process_time
import numpy as np

from . import joint_reserve as motor
from . import small_wave_trial as baseline
from .joint_reserve_fit import FIT, ROOT, archive

live = baseline.live


def trial(p, seed, scene, shifted, empty, weights, state, centers, gains):
    if gains is None:
        return baseline.trial(p,seed,scene,shifted,empty,weights,state,None)
    player = motor.Session(weights,baseline.steering(),state,centers,gains,empty=empty)
    player.vision = live.replay.Optics("paired")
    view = live.Camera(live.replay.view(seed,scene,shifted,"paired"),player)
    row,history,_ = live.s.run(p,player,view,details=True)
    trace = live.guard.Trace()
    for observation, request, receipt in history:
        trace.observe(observation,request,receipt)
    reading = trace.reading()
    row.pop("decision_ms")
    row.update(state=state.tolist(),reading=live.records.bank.pack(reading),
               late=bool(row["active"] and row["hits"] and row["start"]/30.>=row["hits"][0][3]))
    live.replay.verify(row)
    return row,reading


def history(p, scene, shifted, modes, centers, learned):
    agents = {k:live.prior.player("curve") for k in modes}
    rows = {k:[] for k in agents}
    shuffled = np.roll(learned.reshape(motor.K,3),3,axis=0).ravel()
    calls = 0
    for j,offer in enumerate(p):
        seed = scene+j
        empty = live.render.empty(offer,seed,scene,shifted)
        cache = {}
        for k,actor in agents.items():
            state,weights = actor.estimate().values(),actor.weights()
            residual = shuffled if k=="wrong" else learned
            if k=="prior" or not motor.amplitude(state):
                residual = None
            key = (weights.tobytes(),state.tobytes(),None if residual is None else residual.tobytes())
            if key not in cache:
                cache[key] = trial(offer,seed,scene,shifted,empty,weights,state,centers,residual)
                calls += 1
            row,reading = cache[key]
            before = actor.save()
            if k!="frozen" and (k!="once" or not actor.count):
                actor.update(reading)
            rows[k].append(dict(row,before=before,after=actor.save()))
    return rows,calls


def play(spec,modes):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    with np.load(FIT) as d:
        centers,learned = d["centers"],d["gains"]
    games = {k:[] for k in modes}
    calls = 0
    for i,p in enumerate(spec["params"]):
        series,n = history(np.asarray(p),int(spec["camera"][i]),bool(spec["shifted"][i]),
                           modes,centers,learned)
        calls += n
        for k in games:
            games[k].append(series[k])
        if (i+1)%12==0 or i+1==len(spec["params"]):
            print(i+1,calls,round(process_time()-start,1),flush=True)
    for weak in (True,False):
        for k,v in games.items():
            selected = [r for name,g in zip(spec["groups"],v,strict=True) for r in g[1:]
                        if (name in ("weak","slow_weak"))==weak]
            if selected:
                x = archive.audit.summary(selected)
                print("weak" if weak else "other",k,len(selected),x["powers"],x["runs"],x["strict"],
                      np.round(x["measured"],2),flush=True)
    return dict(cpu=process_time()-start,calls=calls,games=games)


def pilot():
    groups = ("weak","slow_weak","weak","slow_weak","lively","nonlinear")
    roster = baseline.roster(202010,24,4,groups)
    trials = play(roster,("prior","initial","frozen"))
    archive.save(ROOT/"pilot.json.gz",dict(trials,roster=roster))


if __name__=="__main__":
    pilot()
