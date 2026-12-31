"""CL1992. Evaluation harness, one public correction per active simulation."""
from dataclasses import asdict, replace
from functools import lru_cache
from time import process_time
import numpy as np

from . import edge_return_pilot as pilot, edge_return_session as active
from . import edge_return_evidence as guard, ready_orientation_practice as render

records = pilot.train.work.records
prior = records.prior
replay = prior.old.replay
s = replay.s
ROOT = pilot.ROOT


class Camera(replay.Delivery):
    def __init__(self,pair,player):
        super().__init__(pair,player.vision)
        self.player = player

    def step(self,data):
        frames = super().step(data)
        if self.player.when is None and self.observer.images is not None:
            self.player.empty = self.observer.images.empty_side
        return frames


class Perturbed(active.Session):
    """Diagnostic calibration error applied only to the sensor observation."""
    def initial(self,obs):
        value = super().initial(obs)
        if self.noise and value.present:
            return replace(value,tilt=value.tilt+self.noise)
        return value


def trial(weights,params,state,cues,empty,bias,p,seed,scene,changed,gate):
    agent = Perturbed(weights,params,state,cues=cues,empty=empty)
    agent.noise = bias
    agent.vision = replay.Optics(gate)
    view = Camera(replay.view(seed,scene,changed,gate),agent)
    row,history,dense = s.run(p,agent,view,details=True)
    trace = guard.public.speed_curve.Trace()
    for args in history:
        trace.observe(*args)
    raw = trace.reading()
    evidence = guard.filter_record(raw,trace.points)
    row["orientation"] = asdict(agent.orientation)
    row["max_shift"] = agent.max_shift
    row["raw"] = records.bank.pack(raw)
    row["supported"] = records.bank.pack(evidence)
    row["reason"] = next((q.reason for _,q,_ in history if q.ended),
                         "timeout" if row["active"] else "waiting")
    row["late"] = bool(row["active"] and row["hits"] and row["start"]/30.>=row["hits"][0][3])
    t = row["start"]
    if row["end"]-t>=15:
        q = np.zeros((1,16,5))
        u = q.copy()
        q[0,1:] = dense[0,t:t+15,-1,s.c.Q]
        u[0,1:] = row["command"][t:t+15]
        row["early_issued"] = s.audit.motion(u)[0].tolist()
        row["early_measured"] = s.audit.motion(q)[0].tolist()
    row["max_ms"] = row.pop("decision_ms")
    replay.verify(row)
    return row


@lru_cache(maxsize=None)
def coefficients(mode):
    return pilot.parameters(mode)


def play(worlds,modes,*,gate="paired",verbose=True):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    games = {key:[] for key in modes}
    broad = prior.player("curve")
    trials = 0
    for i,world in enumerate(worlds):
        players = {key:prior.player("curve") for key in modes}
        for key in modes:
            games[key].append([])
        for j,p in enumerate(world.p):
            seed,scene,changed = world.seeds[j],world.scenes[j],world.shifted[j]
            empty = render.empty(p,seed,scene,changed) if gate=="paired" else None
            cache = {}
            for mode,actor in players.items():
                w = (broad if mode=="freeze_rate" else actor).weights()
                params,cues = coefficients(mode)
                state = (broad if mode=="freeze_gain" else actor).estimate().values()
                bias = (-1. if (i*3+i//10)%2 else 1.)*np.deg2rad(1.5) if mode in ("biased","uncertain") else 0.
                token = w.tobytes(),params.tobytes(),cues,bias,state.tobytes() if cues!="none" else ()
                if token not in cache:
                    cache[token] = trial(w,params,state,cues,empty,bias,p,seed,scene,changed,gate)
                    trials += 1
                row = dict(cache[token],before=actor.save(),weights=w.tolist(),estimate=state.tolist())
                row["reading"] = row.pop("raw" if mode=="curve" else "supported")
                row["filtered"] = bool(mode!="curve" and row.get("raw")!=row["reading"])
                row.pop("raw",None)
                row.pop("supported",None)
                if mode not in ("freeze","freeze_static","broad"):
                    players[mode] = actor = prior.advance(actor,row)
                row["after"] = actor.save()
                games[mode][-1].append(row)
        if verbose and ((i+1)%10==0 or i+1==len(worlds) or gate=="cross"):
            print(i+1,trials,[sum(r["power"] for game in g for r in game) for g in games.values()],
                  round(process_time()-start,2),flush=True)
    return games,trials


def check(count=32,offers=5):
    start = process_time()
    rows = records.load("pilot")[:count]
    worlds = [prior.old.panel.World(np.array(x["params"][:offers]),tuple(x["seed"]+j for j in range(offers)),
                              (x["seed"],)*offers,(x["changed"],)*offers,
                              records.bank.cal.GROUPS[x["index"]],f"practice-{i}")
              for i,x in enumerate(rows)]
    modes = ("guard","start","sense","static","invert","side")
    games,n = play(worlds,modes)
    out = {}
    for k,g in games.items():
        power = np.array([[r["power"] for r in one] for one in g])
        if k=="guard":
            assert (power[:,0]==np.array([x["reference"] for x in rows])).all()
        print(k,power.sum(),[int((power>=j).sum()) for j in (1,2,3,4)],flush=True)
        out[k] = dict(power=power.tolist(),strict=[[r["strict"] for r in one] for one in g],
                      all=s.score([r for one in g for r in one]))
    records.save("paired",dict(trials=n,groups=[w.group for w in worlds],results=out,
                               cpu=process_time()-start))


if __name__=="__main__":
    check()
