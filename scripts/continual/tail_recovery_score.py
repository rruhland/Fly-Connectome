"""CL1482. Independent, simulator-free analysis of the native recovery receipts."""
from hashlib import sha256
from io import StringIO
import gzip
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tail_recovery as run, recovery_scale as scale

ROOT = run.ROOT
ROLES = ("archive",)+run.ROLES


def motion(path):
    # The two previous reads retain the acceleration and incoming movement.
    dx = np.diff(path, axis=0)
    turns = (dx[1:]*dx[:-1] < 0) & (np.minimum(abs(dx[1:]), abs(dx[:-1])) > .001)
    jerk = np.diff(path, n=3, axis=0)
    speed = np.sqrt(np.mean((dx[2:]**2).sum(1)))*60
    return dict(turns=int(turns[1:].sum()), path=float(abs(dx[2:]).sum()),
                speed=float(speed), jerk_speed=float(np.sqrt(np.mean((jerk**2).sum(1)))*60**3/speed)
                if speed else None)


def grade(tape, home):
    q, r = tape.transpose(1, 0, 2)
    errs = abs(np.degrees(q[2:]-home)).max(1)
    last = np.flatnonzero(errs > 1.)
    return dict(measured=motion(q), issued=motion(r), cue=float(errs[-1]), early=float(errs[-5]),
                over=int((errs[:-1] > 1).sum()),
                spare=int(len(errs)-2-last[-1]) if len(last) else len(errs)-1,
                residual=float(abs(np.diff(q[-9:], axis=0)).sum()))


def examples(data):
    sources = [json.loads(gzip.decompress(p.read_bytes()))["games"] for p in run.SOURCES]
    for i, item in enumerate(data["rows"]):
        assert (item["game"], item["panel"]) == divmod(i, 2)
        g = sources[item["panel"]][item["game"]]
        p, rec, cue, won = run.metadata(g)
        assert (rec, cue, won, p["card"]["id"]) == (item["rec"], item["cue"], item["won"], item["uid"])
        base = np.array([o[2:] for o in p["obs"][rec-2:cue+1]])
        home = np.array(p["obs"][0][3])
        if item["game"] == 0:
            np.testing.assert_allclose(item["archive"]["trace"], base, rtol=0., atol=1.e-8)
            assert item["archive"]["paid"]
        output = dict(panel=item["panel"], game=item["game"], uid=item["uid"], awarded=won, ticks=cue-rec)
        pieces = {}
        for role in ROLES:
            tape = base if role == "archive" else np.array(item[role]["trace"])
            assert tape.shape == (cue-rec+3,2,5)
            np.testing.assert_allclose(tape[:3], base[:3], rtol=0., atol=1.e-8)
            np.testing.assert_allclose(tape[:,1,[0,4]], base[:,1,[0,4]], rtol=0., atol=1.e-8)
            z = grade(tape, home)
            if role != "archive":
                z.update(paid=item[role]["paid"], fault=item[role]["fault"])
                check(tape, home, role)
            q, u = tape[:, :, 1:4].transpose(1, 0, 2)/run.COUNT
            windows = scale.native(np.rint(q), u, 2, len(q)-1)
            active = windows[windows[:, :9].any(1)]
            z["active"] = len(active)
            z["bounded"] = int((abs(active[:, :9]).max(1) <= 8).sum())
            pieces[role] = windows
            output[role] = z
        yield output, pieces


def check(tape, home, role):
    """Vector reconstruction from readings. Account for saturation before comparing."""
    home = home[1:4]/run.COUNT
    q, u = tape[:, :, 1:4].transpose(1, 0, 2)/run.COUNT
    x = u[2:-1]
    delta = home-x
    d = delta/2.
    if role == "feedback":
        read = np.rint(q[2:-1])
        d += .15*(x-read)-.3*(read-np.rint(q[:-3]))
    narrow = np.where((abs(delta)<=1.) & (abs(d)<1.), delta, np.clip(np.round(d),-8,8))
    narrow = np.clip(narrow, delta-34, delta+34)
    narrow[1::2] = 0
    limit = .8*5.2/60/run.COUNT
    big = np.sign(delta)*np.minimum(limit, abs(delta)-34.)
    z = x + np.where(abs(delta)>34+1.e-8, big, narrow)
    lo = np.array([-1.7453292519943224,-1.69,-1.6580628494556928])/run.COUNT
    hi = np.array([1.7453292519943366,1.69,1.6580627293335335])/run.COUNT
    np.testing.assert_allclose(np.clip(z,lo,hi), u[3:], rtol=0., atol=1.e-6)


def aggregate(entries):
    res = dict(n=len(entries), eligible=sum(x["awarded"] for x in entries))
    for role in ROLES:
        values = [x[role] for x in entries]
        z = dict(physical={k:{j:float(np.mean([v[k][j] for v in values])) for j in values[0][k]}
                           for k in ("measured", "issued")})
        for key in ("cue","early","over","spare","residual"):
            vals = [x[key] for x in values]
            z[key] = dict(mean=float(np.mean(vals)), median=float(np.median(vals)), maximum=max(vals),
                          minimum=min(vals))
        for k in ("cue", "early"):
            z[k]["lost"] = [v["uid"] for v in entries if v[role][k] > 1 >= v["archive"][k]]
            z[k]["miss"] = sum(v[k] > 1 for v in values)
        for k in ("active", "bounded"):
            z[k] = sum(v[k] for v in values)
        if role != "archive":
            z["retained"] = sum(v["paid"] is True for v in values)
            z["displaced"] = [v["uid"] for v in entries if v[role]["paid"] is False]
            z["faults"] = sum(v["fault"] for v in values)
        res[role] = z
    return res


def score():
    start = process_time()
    path = ROOT/"traces.json.gz"
    data = json.loads(gzip.decompress(path.read_bytes()))
    assert all(run.digest(p) == v for p, v in data["pins"].items())
    paths = {path, Path(__file__), Path(scale.__file__), Path(scale.desk.__file__),
             Path("tests/test_tail_recovery.py")}
    prior = Path("artifacts/cl1480_recovery_scale/results.json")
    paths.add(prior)
    reference = json.loads(prior.read_text())
    raw = scale.desk.recorded()
    desk_hash = sha256(raw.encode()).hexdigest()
    assert desk_hash == reference["pins"][scale.desk.SOURCE]
    records = {k: scale.target(tape) for k, tape in scale.desk.read(StringIO(raw))}
    targets = {"R7":dict(list(records.items())[:10]), "R8":dict(list(records.items())[10:])}
    for panel, name in [("cl1420","original"), ("cl1434","livelier")]:
        offers = []
        for j in range(4):
            f = Path(f"artifacts/cl1442_renew_motion/{panel}/vision/local/part-{j}.json.gz")
            assert run.digest(f) == reference["pins"][str(f)]
            paths.add(f)
            offers.extend(json.loads(gzip.decompress(f.read_bytes())))
        targets[name] = dict(scale.bounce(offers))
    rows, cases = zip(*examples(data), strict=True)
    summary = {"pooled":aggregate(rows)}
    summary.update({label:aggregate([r for r in rows if r["panel"] == i]) for i, label in enumerate(("CL909", "CL914"))
                    if any(r["panel"] == i for r in rows)})
    coverage = {}
    for role in ROLES:
        bank = scale.Index(np.vstack([x[role] for x in cases]))
        coverage[role] = {}
        for group, samples in targets.items():
            scores = {k:scale.compare(v,bank) for k,v in samples.items()}
            coverage[role][group] = dict(summary=scale.summarize(scores), rows=scores)
    pins = {str(p.resolve().relative_to(Path.cwd())):run.digest(p) for p in paths}
    pins[scale.desk.SOURCE] = desk_hash
    return dict(pins={**data["pins"], **pins}, rows=list(rows), summary=summary, coverage=coverage,
                native_cpu=data["cpu"], cpu=process_time()-start)


if __name__ == "__main__":
    output = ROOT/"results.json"
    result = score()
    if sys.argv[1:] == ["--record"]:
        with output.open("x") as f:
            json.dump(result,f,allow_nan=False)
            f.write("\n")
    else:
        expected = json.loads(output.read_text())
        assert result == dict(expected, cpu=result["cpu"])
    print("CPU",result["native_cpu"], result["cpu"])
