"""CL1857. Reconstruct every movement and its physical and observed consequences."""
from pathlib import Path

import numpy as np

from . import travel_rebound as trial, visible_clearance_screen as optics
from .travel_rebound import SIZE, ROOT, sessions, motor, pair, base, src
from .travel_rate_score import films, action, quality, STEP

ROLES = ("ordinary", "carry")
DECISIONS = ROOT/"decisions.json.gz"


def check_prefix(a, b):
    for k in ("warm", "idle", "prefix", "local_body", "release_z", "level", "seed"):
        assert a[k]==b[k]
    trace = list(zip(a["trace"], b["trace"], strict=True))
    changed = next((i for i, (x,y) in enumerate(trace) if x["issued"]!=y["issued"]), None)
    cut = len(trace) if changed is None else changed+1
    assert all(x["obs"]==y["obs"] and x["encoder"]==y["encoder"] for x,y in trace[:cut])
    stop = trace[cut-1][0]["obs"]["now"]
    visible = [[d for d in t["detections"] if d["gate"]["read"]<=stop] for t in (a,b)]
    assert visible[0]==visible[1]
    if changed is None:
        assert a["detections"]==b["detections"]
    return changed


def motion(row, end):
    trace = row["trace"][16:]
    k = next((j for j, a in enumerate(trace) if a["started"]), None)
    if k is None:
        return None
    result = dict(length=min(len(trace), end+1)-k)
    for which in ("measured", "issued"):
        y = np.array([t[which] for t in trace])
        speed, jerk, rapid = quality.metrics(y[None, k-1:end+1])
        result[which] = dict(speed=speed[0], jerk=jerk[0], rapid=rapid[0],
                  frames=len(y[end:end+16])-1,
                  tail=np.linalg.norm(np.diff(y[end:end+16], axis=0), axis=1).sum())
    return result


def score(r, e, policy, play, sim, camera, matched):
    x, state = e["landing"], e["state"]
    if policy is not None:
        ctx = trial.fit.motor.describe(e["frames"], e["origin"], state)
        x = trial.fit.motor.rates(x, ctx, np.array(policy["travel"])[None])[0]
    u, q = play(e["p"][0], e, np.repeat(x[None], 3, axis=0), np.repeat(state[None], 3, axis=0))
    action.record(e, u, q, sim, r)
    n, h = pair.common.grade(sim, e, u[:1])
    peak = optics.grade(r, e["p"][0], camera)
    image = optics.reader.measure(optics.reader.observe(r["detections"]))["peak"]
    return dict(n=int(n[6,0]), high=int(h[6,0]), counts=n[:,0], strict=h[:,0],
                floor=n.min(), strong=h.min(), peak=peak, image=image,
                matched=motion(r, matched), motion=motion(r, stop(r)), until=stop(r),
                contacts=r["contacts"], lesson=motor.observe(r["detections"]))


def stop(row):
    return next((i for i,t in enumerate(row["trace"][16:]) if t["stopped"]), len(row["trace"])-16)


def verify(name, i, policy, files):
    with trial.config(name, i, policy):
        r, proof, _, state = sessions.old.verify(sessions.study.slot(i), sessions.mode(i), files)
    assert not proof["removed"]
    return r, state, proof["cpu"]


def panel(name, params, choices, prior, policy, files, play, sim, camera):
    count, width = SIZE[name]
    rows = []
    for i, meta in enumerate(params):
        if not i%width:
            bank = motor.Memory([])
        a = action.read(name, i, files)
        flag, source = bank.choose(*trial.key(a), "carry")
        choice = choices[i]
        assert flag==choice["active"] and source==choice["source"]
        if flag:
            b, state, cpu = verify(name, i, policy, files)
            np.testing.assert_array_equal(state, meta["state"])
        else:
            b, cpu = a, 0.
        first = check_prefix(a, b)
        end = min(stop(a), stop(b))
        e = films.build(name, i, a, meta)
        baseline = score(a, e, None, play, sim, camera, end)
        earlier = prior[i]
        for key in ("counts", "strict"):
            np.testing.assert_array_equal(baseline[key], np.asarray(earlier[key])[:, 0])
        if flag:
            active = score(b, films.build(name, i, b, meta), policy, play, sim, camera, end)
        else:
            active = baseline
        assert active["lesson"]==choice["lesson"]
        bank.add(*trial.key(b), active["lesson"])
        rows.append(dict(i=i, seed=a["seed"], group=i//width, slot=i%width, chosen=flag, source=source,
                 weak=earlier["weak"], ordinary=baseline, carry=active, first=first, cpu=cpu,
                 predicted=earlier["counts"][6][earlier["choice"][1]],
                 predicted_choice=bool(earlier["choice"][1])))
        print(name, i, flag, pair.cpu(), flush=True)
    assert len(rows)==count*width
    return rows


def movement(subset, key, axis, role):
    data = [r[role][key] for r in subset if r[role][key]]
    lengths = [d["length"] for d in data]
    a = [d[axis] for d in data]
    complete = [r[role][key][axis]["tail"] for r in subset if r[role][key] and
                all(r[s][key][axis]["frames"]==15 for s in ROLES)]
    return dict(**{k:np.average([d[k] for d in a], weights=lengths) for k in ("speed", "jerk")},
                turns=sum(d["rapid"] for d in a), complete=len(complete),
                mean_tail=np.mean(complete) if complete else None, max_tail=max(complete, default=None))


def aggregate(rows):
    common = [r for r in rows if r["first"] is not None and
              all(r[k][x] is not None for k in ROLES for x in ("image", "peak"))]
    y = [[r["carry"][k]-r["ordinary"][k] for k in ("peak", "image")] for r in common]
    out = dict(chosen=sum(r["chosen"] for r in rows),
               changed=sum(r["first"] is not None for r in rows), observed=optics.metrics(y),
               large=optics.metrics([d for d in y if abs(d[0])>5.]))
    for role in ROLES:
        n = np.array([r[role]["n"] for r in rows])
        diff = n-np.array([r["ordinary"]["n"] for r in rows])
        out[role] = dict(**{k:sum(r[role][k] for r in rows) for k in ("n","high","floor","strong")},
             gain=diff.clip(min=0).sum(), loss=-diff.clip(max=0).sum(), lost=((n==0)&(diff<0)).sum(),
             weak=sum(r[role]["n"] for r in rows if r["weak"]),
             reach=(n[:,None]>=np.array([1,2,3,4,8])).sum(0),
             **{key:{axis:movement(rows,key,axis,role) for axis in ("measured","issued")}
                for key in ("motion","matched")})
    return out


def main():
    settings = trial.weights()
    recorded = pair.read(DECISIONS)
    assert src.pins(list(map(Path,recorded["pins"])))==recorded["pins"]
    prior = pair.read(trial.SCREEN)["models"]["survival"]["panels"]
    files = [*trial.inputs(), Path(__file__), ROOT/"OBSERVATION.md", DECISIONS,
             Path(optics.__file__), Path(optics.reader.__file__), Path(optics.audit.__file__),
             Path(quality.__file__), Path(films.__file__), *films.inputs()]
    panels, holds = {}, []
    with pair.runtime() as (play, sim), optics.audit.runtime() as camera:
        for name in SIZE:
            params, _ = films.records(name, files)
            rows = panel(name, params, recorded["panels"][name], prior[name]["rows"],
                         settings, files, play, sim, camera)
            panels[name] = dict(rows=rows, total=aggregate(rows))
    for i in range(48, 52):
        r, _, cpu = verify("original", i, settings, files)
        assert r["level"] is None and not any(t["started"] for t in r["trace"])
        holds.append(dict(seed=r["seed"], cpu=cpu))
    rows = [r for p in panels.values() for r in p["rows"]]
    base.write(ROOT/"results.json.gz", dict(panels=panels, holds=holds, total=aggregate(rows),
               pins=src.pins(files), cpu=pair.cpu(), generation=recorded["cpu"]))


if __name__=="__main__":
    main()
