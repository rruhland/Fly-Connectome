"""CL1889. Chronological camera reader, paired reissue and offline-only graders."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess

import numpy as np

from . import setup_generalization as learner, setup_generalization_panel as panel
from . import desk_deadline_clock as clock, drift_evidence_score as data
from . import rim_authority_score as mechanical, table_observer
from .setup_generalization_panel import source, ROOT, PLAN, LOCK

pair, old, bench = source.pair, source.old.old, mechanical.setup
SCALE = ROOT.parent/"cl1417_wrist_prior/results.json"
ENC = data.lens.DESK.replace("optical.csv", "readings.csv")
RESULT = ROOT/"results.json.gz"
KEYS = ("reset", "latest", "pooled", "frozen")


def ready(film, constants, scale):
    """Only wrist detector features, initial references and sensed joint angles."""
    initial = dict(prefix=dict(prep=[{k:t[k] for k in ("issued","encoder")}
                                    for t in film["prefix"]["prep"]]),
                   idle=[dict(issued=film["idle"][-1]["issued"])])
    state = table_observer.state(initial, "table", None, constants)
    response = state[:24].reshape(3, 8)[:, :3].sum(1)
    np.testing.assert_allclose(response, film["local_body"], atol=1.e-10, rtol=0)
    wrist = film["x"]["wrist"]
    return learner.Key(() if wrist is None else tuple(np.array(wrist)/scale), tuple(response)), state


def activation(detections, origin):
    """Previous frames including those that did not yet pass the release gate."""
    held, visible = [], []
    for d in detections:
        g = d["gate"]
        if g["read"] > origin:
            break
        if len(held) < 5:
            if d["ball"] and d["face"]:
                held.append(d["ball"][2])
            else:
                held.clear()
        if d["ball"] and d["face"]:
            visible.append((1000*(g["read"]-origin), 1000*(g["stamp"]-origin),
                            d["ball"][0]-d["face"][0]))
    assert len(held) == 5
    scale = median(held)
    return [(r, t, x/scale) for r, t, x in visible]


def stream(memory, key, forecast, series, encoders, age):
    """Consume the current flight, after the activation decision has been copied."""
    row = dict(forecast=forecast, revision=None, target=None)
    points = []
    first = None
    for p in data.obs.observations(series.frames, True):
        points.append(p)
        if len(points) < 3:
            continue
        a, q, b = points[-3:]
        if not q.gap < min(3.8, a.gap, b.gap):
            continue
        now = q.stamp, series.x[q.slot]
        if first is None:
            first = now
            row.update(first=q.stamp, confirmed=b.read)
            speed = learner.velocity(now, (b.stamp, series.x[b.slot]), b.read, encoders, age)
            row["revision"] = learner.revise(forecast, speed, b.stamp-q.stamp)
        else:
            speed = learner.velocity(first, now, b.read, encoders, age)
            row.update(second=q.stamp, outcome_read=b.read, target=speed)
            memory.learn(key, forecast, speed)
            break
    return row


def desk(pins, age):
    raw = subprocess.check_output(["git", "show", ENC])
    pins[ENC] = sha256(raw).hexdigest()
    readings = list(csv.DictReader(raw.decode().splitlines()))
    memory = learner.Memory()
    key = learner.Key()
    out = []
    for i, (name, s) in enumerate(data.desk(pins)):
        prefix = [(f.read, f.stamp, x) for f, x in zip(s.frames, s.x, strict=True) if f.read <= 0]
        decision = memory.predict(key, prefix)
        enc = [(float(v["read_ms"]), [float(v[f"enc_{j}_deg"]) for j in ("shoulder","elbow","wrist")])
               for v in readings if int(v["id"]) == name]
        row = stream(memory, key, decision, s, enc, age)
        if row["target"] is not None:
            row.update(mid=row["second"]-age, lead=row["second"]-age-row["confirmed"])
        out.append(dict(row, seed=name, slot=i, group=0, active=True))
    return out


def observed(film, proof, key, memory):
    detections = film["detections"]
    origin = source.timing.onset(film)
    if origin is None:
        return dict(active=False, forecast=None, target=None, revision=None)
    prediction = memory.predict(key, activation(detections, origin))
    series = data.simulation(detections)
    q = [(1000*(t["obs"]["now"]-origin), t["encoder"]) for t in film["trace"][16:]]
    row = stream(memory, key, prediction, series, q, 40)
    # Only independent grading below this line. Never update from clocks or absolute centers.
    analysis = source.timing.timing(film, None)
    receipts, = proof["receipts"]
    exposure = clock.simulation(analysis, film, receipts)["kept"]
    endpoint = series.endpoint(True)
    row.update(active=True, exposure=exposure, actual=analysis["actual"])
    if endpoint:
        assert (row["first"],row["second"]) == (endpoint["first"],endpoint["second"])
        a, b = exposure[:2]
        positions = {t.stamp:series.ball[t.slot] for t in series.frames}
        dx = positions[b["host"]]-positions[a["host"]]
        row.update(mid=b["mid"], lead=b["mid"]-row["confirmed"], raw=endpoint["drift"],
                   age=b["host"]-b["mid"], ball=20000.*dx/(b["mid"]-a["mid"]))
    return row


def compare(rows, target="target"):
    cases = [r for r in rows if r.get(target) is not None]
    if not cases:
        return dict(offers=len(rows), n=0)
    y = np.array([r[target] for r in cases])
    def errors(k):
        return np.array([r["forecast"]["speed"][k] for r in cases])-y
    stats = {}
    for k in cases[0]["forecast"]["speed"]:
        signed = errors(k)
        advantage = np.abs(signed)-np.abs(errors("carry"))
        stats[k] = dict(mae=np.mean(np.abs(signed)), bias=np.mean(signed),
                        sign=np.sum((y+signed)*y > 0),
                        better=np.sum(advantage > 1.e-9), worse=np.sum(advantage < -1.e-9))
    revised = [r for r in cases if r.get("revision") and r["lead"] > 0]
    revision = {k:np.mean([abs(r["revision"][k]-r[target]) for r in revised])
                for k in ("activation", "early", "carry")} if revised else {}
    return dict(offers=len(rows), n=len(cases), positive=np.sum(y > 0), estimates=stats,
                median=np.median(y), revision=revision, revised=len(revised),
                supported=sum(bool(r["forecast"]["matches"]) for r in cases))


def summarize(rows):
    later = [r for r in rows if r["slot"] > 0]
    reports = dict(all=compare(rows), later=compare(later), ball=compare(later, "ball"),
                   slot=[compare([r for r in rows if r["slot"] == j])
                         for j in range(max(r["slot"] for r in rows)+1)],
                   active=sum(r["active"] for r in rows))
    groups = sorted({r["group"] for r in rows})
    if len(groups)>1:
        omit = [compare([r for r in later if r["group"] != g]) for g in groups]
        q = reports["later"]["estimates"]
        reports.update(omit=omit, passed=bool(
            0 < reports["later"]["positive"] < reports["later"]["n"]
            and all(q["carry"]["mae"] <= .9*q[k]["mae"] for k in KEYS)
            and all(r["estimates"]["carry"]["mae"] < r["estimates"][k]["mae"]
                    for k in KEYS for r in omit)))
    usable = [r for r in rows if "mid" in r]
    if usable:
        reports.update(timing={k:source.timing.quad([r[k] for r in usable])
                               for k in ("mid", "lead")})
        if "actual" in usable[0]:
            measured = [r for r in usable if len(r["actual"])>=2]
            reports["timing"].update(age=source.timing.quad([r["age"] for r in usable]),
                actual=source.timing.quad([r["actual"][1]-r["confirmed"] for r in measured]),
                outlier=sum(max(abs(r["exposure"][j]["mid"]-r["actual"][j]) for j in (0,1))>50
                            for r in measured), absent=len(usable)-len(measured))
    return reports


def fetch(path, files):
    cost = path.with_name("cost-"+path.name.removesuffix(".gz"))
    proof = json.loads(cost.read_bytes())
    assert proof["pins"][str(path)] == sha256(path.read_bytes()).hexdigest()
    files.extend([cost,path])
    film, = pair.read(path)
    return film, proof


def first(x):
    changed = np.flatnonzero(x)
    return None if not len(changed) else int(changed[0]+1)


def reissue(i, film, state, forecast, physics, play, sim):
    params, fit, weights = physics
    with panel.config(i) as j:
        p = old.mechanics(j, film, params)
        e = bench.prepare(j, film, p, state, source.law("online"), fit)
    x = learner.requests(e["x"], weights, forecast)
    u, q, slots = mechanical.evaluate(e, film, x, play, sim)
    np.testing.assert_array_equal(u[0], e["tape"])
    np.testing.assert_allclose(q[0], [t["measured"][1:4] for t in film["trace"][16:]], atol=1.e-8, rtol=0)
    h = sim(p, u[:1], e["setup"])[0]
    np.testing.assert_allclose(h[h[:,3]>0,:5], np.array(e["r"]["expected"]).reshape(-1,5),
                               atol=1.e-7, rtol=0)
    assert slots[0]["n"] == old.check.count(film,45) and slots[0]["high"] == old.check.count(film,50)
    start = e["r"]["start"]
    assert (start is not None) == (forecast is not None)
    if start is not None:
        assert (u[:,:start] == u[0,:start]).all()
    for j, slot in enumerate(slots):
        event = first((np.abs(q[j]-q[0]) >= learner.skill.STEP*.5).any(axis=1))
        began = slot["first"]
        cutoff = min((slots[k]["hits"][1,3] if len(slots[k]["hits"])>1 else 0.) for k in (0,j))
        slot.update(measured=event, changed_at_start=began is not None and began==start+1,
                    early_issue=began is not None and began/30 < cutoff,
                    early_measured=event is not None and event/30 < cutoff,
                    first_vs_full=first((u[j]!=u[1]).any(axis=1)))
    return dict(seed=film["seed"], i=i, panel="original", start=start, stop=e["stop"],
                **dict(zip(learner.ACTORS, slots, strict=True)))


def motor_summary(rows):
    out = {}
    for k in learner.ACTORS:
        slot = mechanical.stats(rows, k)
        changed = [r[k]["first_vs_full"] for r in rows]
        slot.update(changed_vs_full=sum(t is not None for t in changed),
                    activation_vs_full=sum(t is not None and t == r["start"]+1
                                           for t,r in zip(changed,rows,strict=True)),
                    **{field:sum(r[k][field] for r in rows)
                       for field in ("changed_at_start","early_issue","early_measured")})
        out[k] = slot
    return out


def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    files = [PLAN, SCALE, *source.inputs(), Path(__file__), pair.run.CPP, table_observer.TRAIN,
             *(Path(m.__file__) for m in (panel, source, learner, learner.skill, source.timing, data,
               data.lens, data.obs, data.model, clock, table_observer, table_observer.train, old,
               old.films, old.audit, mechanical, bench, bench.governor.screen, pair, pair.common,
               pair.fit, pair.fit.timing, pair.fit.law, mechanical.prior.verifier,
               mechanical.prior.verifier.quality, mechanical.prior.verifier.quality.motion_quality))]
    pins = {}
    groups = {f"desk{age}":desk(pins,age) for age in (10,40,70)}
    scale = np.array(json.loads(SCALE.read_bytes())["models"][-1]["scale"])
    constants = table_observer.learned()
    physics = old.archive.sim.constants(), bench.governor.screen.weights(), np.array(source.law("online")["depth"])
    motor, holds, generation = [], [], 0.
    with pair.runtime() as (play, sim):
        for name, length, indices in (("natural",4,range(24)), ("visible",6,range(24)),
                                      ("hidden",6,range(24,36))):
            groups[name] = []
            for i in indices:
                g, slot = divmod(i,length)
                if not slot:
                    memory = learner.Memory()
                path = source.path(i,"online") if name=="natural" else panel.path(i)
                film, proof = fetch(path, files)
                key, state = ready(film, constants, scale)
                row = observed(film, proof, key, memory)
                groups[name].append(dict(row, group=g, slot=slot, seed=film["seed"],
                                         wrist=key.wrist, response=key.response))
                if name != "natural":
                    assert film["seed"] == panel.FIRST+i and proof["pins"][str(PLAN)] == LOCK
                    generation += proof["cpu"]
                    motor.append(reissue(i, film, state, row["forecast"], physics, play, sim))
                if slot==length-1:
                    print(name, g, round(pair.cpu(),2), flush=True)
        for i in (36,37):
            film, proof = fetch(panel.path(i), files)
            generation += proof["cpu"]
            assert film["seed"] == panel.FIRST+i and film["level"] is None
            assert not any(t["started"] for t in film["trace"])
            holds.append(film["seed"])
    stats = {name:summarize(rows) for name, rows in groups.items()}
    results = {name:motor_summary(rows) for name,rows in
               (("visible",motor[:24]),("hidden",motor[24:]),("all",motor))}
    out = dict(groups=groups, predictions=stats, actions=motor, motor=results, holds=holds,
               pins=source.films.src.pins(files)|pins, generation=generation, cpu=pair.cpu())
    source.sessions.base.write(RESULT, out)


if __name__ == "__main__":
    main()
