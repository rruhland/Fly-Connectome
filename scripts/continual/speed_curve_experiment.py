"""CL1981. Responsive public evidence and memory callbacks for offline evaluation."""
from dataclasses import replace
from functools import lru_cache
import json
import numpy as np

from . import speed_curve_practice as p

learn = p.learner
old = p.PARENT
DEFAULT = 198103


@lru_cache(maxsize=None)
def file(kind,fit):
    with np.load(p.ROOT/f"{kind}-{fit}.npz") as data:
        return dict(data)


def player(mode,fit=DEFAULT):
    if mode in p.NAMES or mode=="body":
        return old.init(mode)
    action = dict(curve="carry",start="carry",refit="flat",shuffled="carry").get(mode,mode)
    kind = "constant" if mode=="constant" else "flat" if mode=="refit" else "curve"
    model = file(kind,fit)
    gains = model["start"] if mode=="start" else model["gains"]
    return learn.Memory(model["prior"],gains,kind,action)


def restore(actor):
    saved = json.loads(json.dumps(actor.save()))
    new = learn.Memory(actor.prior,actor.gains,actor.kind,actor.mode)
    new.restore(saved)
    np.testing.assert_array_equal(actor.weights(),new.weights())
    return new


def observe(history,*,sparse=False):
    """A memory-only perturbation omits samples in a fixed delivered order."""
    trace = p.bank.public.Trace()
    number = 0
    for obs,proposal,receipt in history:
        if sparse:
            batch = tuple(x for i,x in enumerate(obs.frames) if (number+i)%3!=1)
            number += len(obs.frames)
            obs = replace(obs,frames=batch)
        trace.observe(obs,proposal,receipt)
    return trace.reading()


def advance(actor,row):
    if isinstance(actor,learn.Memory):
        actor.update(p.bank.public.Reading(**row["reading"]) if row["reading"] is not None else None)
        return restore(actor)
    return old.replay.update(actor,row)


def trial(w,p0,seed,scene,changed,gate,sparse=False):
    row,history,_ = old.replay.trial(w,p0,seed,scene,changed=changed,gate=gate,
                                     details=True,normalized=True)
    old.replay.verify(row)
    row["reading"] = p.bank.pack(observe(history,sparse=sparse))
    row.pop("older")
    row.pop("next")
    return row


def play(worlds,modes,*,fit=DEFAULT,gate="paired",sparse=False,verbose=True):
    t0 = p.process_time()
    actors = [{key:player(key,fit) for key in modes} for _ in worlds]
    games = {key:[[] for _ in worlds] for key in modes}
    trials = 0
    for j in range(len(worlds[0].p)):
        outputs = []
        for i,world in enumerate(worlds):
            cache,rows = {},{}
            for key in modes:
                actor = actors[i][key]
                w = actor.weights()
                token = w.tobytes()
                if token not in cache:
                    cache[token] = trial(w,world.p[j],world.seeds[j],world.scenes[j],
                                         world.shifted[j],gate,sparse=sparse)
                    trials += 1
                row = dict(cache[token],before=actor.save(),weights=w.tolist())
                if isinstance(actor,learn.Memory):
                    row["estimate"] = actor.estimate().values().tolist()
                rows[key] = row
            outputs.append(rows)
        eligible = [i for i,r in enumerate(outputs)
                    if "shuffled" in modes and r["shuffled"]["reading"] is not None]
        foreign = dict(zip(eligible,eligible[1:]+eligible[:1]))
        for i,rows in enumerate(outputs):
            for key,row in rows.items():
                src = foreign.get(i,i) if key=="shuffled" else i
                actor = advance(actors[i][key],outputs[src][key])
                actors[i][key] = actor
                row.update(after=actor.save(),source=src)
                games[key][i].append(row)
        if verbose:
            print("offer",j,"trials",trials,"powers",*[sum(x[j]["power"] for x in games[k]) for k in modes],
                  "cpu",round(p.process_time()-t0,2),flush=True)
    return games,trials


def pilot(fit=DEFAULT,count=48,reps=4):
    t0 = p.process_time()
    modes = ("curve","start","flat","reverse","raw","reset","carry","desk","body_fit")
    inputs = p.bank.read(p.bank.PILOT)
    pick = inputs["rows"][:count]
    worlds = [old.panel.World(np.array(x["params"][:reps]),tuple(x["seed"]+j for j in range(reps)),
                              (x["seed"],)*reps,(x["changed"],)*reps,p.bank.cal.GROUPS[x["index"]],f"pilot-{i}")
              for i,x in enumerate(pick)]
    games,n = play(worlds,modes,fit=fit)
    out = {}
    for key,rows in games.items():
        val = np.array([[r["power"] for r in g] for g in rows])
        if key!="desk":
            assert (val[:,0]==np.array([x["reference"] for x in pick])).all()
        out[key] = val
        print(key,val.sum(),[(val>=k).sum().item() for k in (1,2,3,4)],flush=True)
    return dict(cpu=p.process_time()-t0,fit=fit,trials=n,groups=np.array([w.group for w in worlds]),**out)


if __name__=="__main__":
    parser = p.argparse.ArgumentParser()
    parser.add_argument("--fit",type=int,default=DEFAULT)
    args = parser.parse_args()
    path = p.ROOT/f"paired-{args.fit}.npz"
    if path.exists():
        raise FileExistsError(path)
    result = pilot(**vars(args))
    with path.open("xb") as stream:
        np.savez_compressed(stream,**result)
