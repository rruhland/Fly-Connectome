"""CL1899. Fixed-optics paired reissue with cross-fitted public priors."""
from hashlib import sha256
from pathlib import Path
import numpy as np

from . import reversal_margin as model, shared_reversal_replay as earlier
from .reversal_margin import ROLES

ROOT = Path("artifacts/cl1899_reversal_margin")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "47745d2c272989719c2140ee1080d860c6e848ee52b3da86c087e9b265a10df5"
DATA = ROOT/"results.json.gz"
TRAIN = ("development", "raised40", "raised80")
PANELS = (*TRAIN, "varied", "aim")


def history(name, i):
    return i//6+6 if name == "varied" else i//4


def prior(samples, group):
    retained = [r for r in samples if r["panel"] in TRAIN and r["history"] != group
                and r["cue"] is not None and r["lesson"] is not None]
    fit = model.fit((r["cue"], r["lesson"]) for r in retained)
    return dict(fit, donors=[[r["panel"], r["i"]] for r in retained])


def sample(film, name, i):
    from . import arc_balance
    active = [t for t in film["trace"][16:] if t["started"] and not t["stopped"]]
    cue = model.first(active)
    label = None
    if cue is not None:
        encoders = [(t["obs"]["now"]*1000., t["encoder"], t["stopped"]) for t in film["trace"]]
        hits = arc_balance.observe(film["detections"], encoders)["regular"]["segments"]
        h = hits[1] if len(hits) > 1 else None
        if h and h["eligible"] and h["rise"] > 0:
            label = h["rise"]
    return dict(cue=cue, lesson=label, i=i, seed=film["seed"], history=history(name,i), panel=name)


def examples(files):
    from . import aim_margin_score as aim
    while_aim = earlier.read(aim.RESULT)["rows"]["80"]
    for name, i, film, e, _ in earlier.source_inputs(files):
        if name == "lively":
            break
        yield name, i, film, e
    fit = aim.bench.governor.screen.weights()
    for i, row in enumerate(while_aim):
        changed = bool(row["aimed"]["change"])
        path = aim.exp.path(i,80) if changed else aim.exp.prior.path(i,80)
        files.append(path)
        film, = aim.pair.read(path)
        assert row["seed"] == film["seed"]
        if i >= 24:
            assert film["level"] is None and not any(t["started"] for t in film["trace"])
            yield "aim", i, film, None
            continue
        state = row["aim"]
        p = np.asarray(state["params"])
        cfg = aim.exp.config(i,80) if changed else aim.exp.prior.config(i,80)
        with cfg:
            e = aim.bench.prepare(i, film, p, np.asarray(state["state"]), aim.study.law("online"), fit)
        yield "aim", i, film, e


def grade(rec, film, e, reference, play, sim):
    from . import setup_generalization_score as source, motion_alternative
    pos = model.first(e["frames"])
    trigger = rec["cue"]
    assert (trigger is None) == (pos is None)
    if pos is not None:
        np.testing.assert_array_equal(pos["x"], trigger["x"])
    _, w = earlier.variants(e["x"],e["frames"])
    camera = w[earlier.ROLES.index("camera")]
    scale = np.array([0 if trigger is None else rec["forecast"]["scale"][k] for k in ROLES])
    weights = scale[:,None]*camera
    x = earlier.policy.blend(e["x"], weights)
    u,q,slots = source.mechanical.evaluate(e,film,x,play,sim)
    start, stop = e["r"]["start"], e["stop"]
    p, = e["p"]
    np.testing.assert_array_equal(u[0],e["tape"])
    np.testing.assert_allclose(q[0],[t["measured"][1:4] for t in film["trace"][16:]],atol=1.e-8,rtol=0.)
    hit = sim(p,u[:1],e["setup"])[0]
    np.testing.assert_allclose(hit[hit[:,3]>0,:5],np.asarray(e["r"]["expected"]).reshape(-1,5),
                               atol=1.e-7,rtol=0.)
    assert slots[0]["n"] == source.old.check.count(film,45)
    cutoff = None if trigger is None else (start+trigger["index"]+p[107])/30
    if reference is not None:
        for j, key in enumerate(("base","camera")):
            np.testing.assert_array_equal(u[j,:,1:4],reference[key]["pitch"])
            np.testing.assert_array_equal(slots[j]["shifts"],reference[key]["shifts"])
    if trigger is not None:
        np.testing.assert_array_equal(q[:,:start+trigger["index"]+1],
                                      np.repeat(q[:1,:start+trigger["index"]+1],len(q),axis=0))
    for j, slot in enumerate(slots):
        slot["hits"] = slot["hits"][slot["hits"][:,3] > 0,:5]
        slot["complete"] = None
        if start is not None and stop < len(u[j]):
            tape = np.pad(u[j],((0,max(0,stop+15-len(u[j]))),(0,0)),mode="edge")
            measured = motion_alternative.measured(p,tape)
            np.testing.assert_allclose(measured[:len(q[j]),1:4],q[j],atol=1.e-8,rtol=0.)
            slot["complete"] = np.linalg.norm(np.diff(measured[stop:stop+16],axis=0),axis=1).sum()
        if trigger is None or not scale[j]:
            np.testing.assert_array_equal(u[0],u[j])
        elif slot["first"] is not None:
            assert slot["first"] >= start+trigger["index"]+1
        slot.update(weights=weights[j],pitch=u[j,:,1:4].astype(int))
        clock = (np.arange(len(u[j]))+p[107])/30
        slot["issue"] = earlier.onset((u[j] != u[0]).any(1),clock)
        slot["moved"] = earlier.onset((abs(q[j]-q[0])>=.5*(360./4096.)).any(1),clock)
        due = min((slots[k]["hits"][1,3] if len(slots[k]["hits"])>1 else 0.) for k in (0,j))
        for field, suffix in (("issue","issue"),("moved","move")):
            slot["before_"+suffix] = slot[field] is not None and slot[field]<due
    return dict(rec,when=cutoff,deadline=e["deadline"],start=start,stop=stop,
                **dict(zip(ROLES,slots,strict=True)))


def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    from . import setup_generalization_score as source, arc_balance, aim_margin_score as aim, opening_replay
    files = [PLAN, earlier.DATA, aim.RESULT, Path(__file__),
             *(Path(m.__file__) for m in (model, earlier, earlier.policy, arc_balance, arc_balance.arc,
                                           source, aim, aim.exp, opening_replay))]
    training = []
    for name in TRAIN:
        h = {"development":0,"raised40":40,"raised80":80}[name]
        for i in range(24):
            path = aim.exp.prior.path(i,h)
            film, = aim.pair.read(path)
            training.append(sample(film,name,i))
    memory = [prior(training,g) for g in range(7)]
    ref = earlier.read(earlier.DATA)["rows"]
    rows, controls = {name:[] for name in PANELS}, {name:[] for name in PANELS}
    with aim.pair.runtime() as (play,sim):
        for name, i, film, e in examples(files):
            if e is None:
                controls[name].append(film["seed"])
                continue
            record = sample(film,name,i)
            index = min(6,record["history"])
            record["forecast"] = model.predict(memory[index],record["cue"])
            record["recovered"] = name=="aim" and ref["raised80"][i]["start"] is None and e["r"]["start"] is not None
            reference = ref[name][i] if name in ref else None
            rows[name].append(grade(record,film,e,reference,play,sim))
            if i+1 == (36 if name=="varied" else 24):
                print(name, aim.pair.cpu(), {k:int(sum(r[k]["n"] for r in rows[name])) for k in ROLES},flush=True)
    earlier.outputs(DATA,dict(memory=memory,rows=rows,holds=controls,
                              pins={str(p):sha256(p.read_bytes()).hexdigest() for p in files}))
    print("CPU",aim.pair.cpu())


if __name__ == "__main__":
    main()
