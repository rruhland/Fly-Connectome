"""CL1877. Matched mechanical trials on joined camera streams. No deployment."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import flight_support as archive, pitch_slew_fit as earlier, pitch_harmonic as motor
from .flight_support import pair, films
from . import rim_authority_setup as setup
from .cycle_entry_score import verifier


ROOT = Path("artifacts/cl1877_pitch_harmonic")
PROTOCOL = "f1a75a328019b98ee9b733fa3077c56f1e4a9b927eef188e5ec1abd9a6600add"
DEV = ROOT/"development.json.gz"
TEST = ROOT/"replication.json.gz"
STEP = 360/4096
ARMS = ("issued", "measured")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source():
    """Keep all independent final limiting and hold rules from the archived controller."""
    old_source = earlier.source()
    term = 'residual[i]=target[i]-2*v[i]+du[i][1]/tick;'
    assert old_source.count(term) == 1
    return old_source.replace(term, term[:-1]+'+x[21]*v[i];')


@contextmanager
def runtime():
    with TemporaryDirectory() as folder:
        cpp = Path(folder)/"pitch_harmonic.cpp"
        cpp.write_text(source())
        with patch.object(pair.run, "CPP", cpp), pair.runtime() as engines:
            yield engines


def records(files, repeat):
    reference = setup.latest.RESULT if repeat else setup.prior.RESULT
    files += [setup.BANK, Path(setup.__file__), reference]
    rows = pair.read(reference)["rows"]
    source = islice(setup.batch(), 96, None) if repeat else islice(setup.batch(), 96)
    for (d, e, film), row in zip(source, rows, strict=True):
        assert row["seed"] == d["seed"] == film["seed"]
        assert (d["name"] == "repeat") == repeat
        files.append(Path(d["file"]))
        yield d["name"], row, film, e


def extend(e):
    """At an observed expiry extend the *same hold* for a full 15 pitch intervals."""
    n = len(e["tape"])
    if e["r"]["start"] is None or e["stop"] >= n:
        return e
    add = max(0, e["stop"]+16-n)
    return dict(e, tape=np.pad(e["tape"], ((0, add), (0,0)), mode="edge"))


def reissue(e, p, state, film, x, play):
    n = len(e["tape"])
    u, qq = play(p, extend(e), x, np.repeat(state[None], len(x), axis=0), detail=True)
    np.testing.assert_array_equal(u[0, :n], e["tape"])
    trace = film["trace"][16:]
    np.testing.assert_allclose(qq[0, :n, :3], [t["measured"][1:4] for t in trace], atol=1e-8, rtol=0)
    pair.common.validate(e, u[:, :n])
    if len(u[0]) > n:
        assert np.all(u[:, n:] == u[:, n-1:n])
    start = e["r"]["start"]
    if start is not None:
        for i, variant in enumerate(x):
            on = np.flatnonzero(variant[:, 10])
            if not len(on):
                np.testing.assert_array_equal(u[i], u[0])
                continue
            end = start+on[0]
            np.testing.assert_array_equal(u[i,:end], u[0,:end])
            np.testing.assert_allclose(qq[i,:end+1,:3], qq[0,:end+1,:3], atol=1e-10, rtol=0.)
    return u[:, :n], qq


def grades(sim, e, p, u):
    h = np.array([sim(pair.fit.timing.desynchronize(p,j), u, e["setup"]) for j in range(-6,7)])
    n, high = [np.stack([pair.run.fit.prev.count(b, e["deadline"], mm) for b in h]) for mm in (45,50)]
    before = h[6,0]
    np.testing.assert_allclose(before[before[:,3]>0,:5], np.array(e["r"]["expected"]).reshape(-1,5),
                               atol=1e-7, rtol=0.)
    active = archive.tally(h.transpose(1,0,2,3),e["deadline"])
    np.testing.assert_array_equal(n,active["primary"].T)
    return n, high, active, h[6]


def movement(r, u, q, start, stop):
    m = verifier.quality.movement(u, q, start, stop, r)
    if not m:
        return None
    out = {k:m[k] for k in ("length", "tail_frames", "tail")}
    for arm in ARMS:
        z = m[arm]
        out[arm] = dict(rapid=z["rapid"], **z["axes"]["arm"])
    return out


def episode(panel, row, film, e, play, sim):
    p, = e["p"]
    state, j, clock = e["state"], e["switch"], e["cycle"]
    x = motor.features(e["x"], j, clock)
    i = row["i"]
    start, stop = e["r"]["start"], e["stop"]
    assert row["entry"] == (None if j is None else start+j+1)
    if j is None:
        x = x[:1]
    u, qq = reissue(e,p,state,film,x,play)
    n, high, active, h = grades(sim,e,p,u)
    for obs, key in ((n, "phases"),(high, "high_phases")):
        np.testing.assert_array_equal(obs[:,0], row["join"][key])
    assert active["rises"][0,6] == row["join"]["rises"]
    length = len(u[0])
    tails = None
    if start is not None and stop < length:
        tails = np.linalg.norm(np.diff(qq[:,stop:stop+16,:3],axis=1),axis=2).sum(1)
    slots = []
    for k, tape in enumerate(u):
        changes = np.flatnonzero((tape!=u[0]).any(1))
        q = qq[k,:length,:3]
        record = dict(n=n[6,k], high=high[6,k], floor=n[:,k].min(), strong=high[:,k].min(),
                      phases=n[:,k], high_phases=high[:,k], rises=active["rises"][k,6],
                      active=active["all"][k,6], active_floor=active["all"][k].min(),
                      first=int(changes[0])+1 if len(changes) else None, changes=len(changes),
                      contacts=h[k,h[k,:,3]>0,:5], motion=movement(film,tape,q,start,stop),
                      pitch_tail=None if tails is None else tails[k])
        if j is not None:
            record.update(issued=tape[:,1:4].astype(int), measured=q)
        slots.append(record)
    return dict(seed=row["seed"], panel=panel, i=i, entry=row["entry"], start=start, stop=stop,
                length=length, clock=clock, slots=slots)


def pick(r, k):
    return r["slots"][k if r["entry"] is not None else 0]


def motion_stats(choices):
    values = [m["motion"] for m in choices if m["motion"]]
    pitch = [m["pitch_tail"] for m in choices if m["pitch_tail"] is not None]
    observed = [m["tail"] for m in values if m["tail_frames"] == 15]
    def tails(t):
        return dict(n=len(t), mean=np.mean(t), worst=np.max(t)) if t else None
    output = dict(n=len(values), pitch=tails(pitch), observed=tails(observed))
    for arm in ARMS:
        valid = [m for m in values if m[arm]["jerk_per_speed"] is not None]
        output[arm] = {
            key: np.average([m[arm][key] for m in valid], weights=[m["length"]-1 for m in valid])
            for key in ("speed", "jerk", "jerk_per_speed")
        }
        for key in ("reversals", "rapid"):
            output[arm][key] = sum(m[arm][key] for m in values)
    return output


def metrics(rows, k):
    choices = [pick(r, k) for r in rows]
    active = [z for r,z in zip(rows, choices, strict=True) if r["entry"] is not None]
    n = np.array([z["n"] for z in choices])
    b = np.array([pick(r, 0)["n"] for r in rows])
    d = n-b
    losses = {str(j): int(sum((b>=j)&(n<j))) for j in (1,2,3,4,8)}
    return dict(**{key: sum(z[key] for z in choices)
                   for key in ("n", "high", "floor", "strong", "rises", "active", "active_floor")},
                reach=(n[:,None]>=np.arange(1,9)).sum(0), displaced=losses, median=np.median(n),
                gains=d.clip(min=0).sum(), losses=-d.clip(max=0).sum(),
                changed=sum(z["first"] is not None for z in choices),
                changes={str(r["seed"]): int(delta) for r, delta in zip(rows, d, strict=True) if delta},
                all_motion=motion_stats(choices), motion=motion_stats(active))


def checks(base, now):
    b, t = base["motion"], now["motion"]
    checks = {}
    for arm in ARMS:
        checks[arm+"_speed"] = abs(t[arm]["speed"]/b[arm]["speed"]-1.) <= .05
        checks[arm+"_jerk"] = t[arm]["jerk_per_speed"] < b[arm]["jerk_per_speed"]
        checks[arm+"_rapid"] = t[arm]["rapid"] <= b[arm]["rapid"]
    for tail, kind in (("pitch","mean"), ("pitch","worst"), ("observed","mean")):
        checks[tail+"_"+kind] = t[tail] is not None and t[tail][kind] <= b[tail][kind]+1.e-10
    return {k:bool(v) for k,v in checks.items()}


def ranking(stats, i):
    b, z = stats[0], stats[i]
    return [sum(z["displaced"][str(k)] for k in (1,2,4)),
            sum(max(0, b[key]-z[key]) for key in ("n","floor","strong","active")),
            sum(not v for v in checks(b, z).values()),
            z["motion"]["measured"]["jerk_per_speed"],
            z["motion"]["issued"]["jerk_per_speed"], i]


def ceiling(rows):
    """A diagnostic bound with per-offer knowledge of outcomes. Never a player."""
    legal, powers = [], []
    for r in rows:
        b = pick(r, 0)
        choices = r["slots"]
        powers.append(max(c["n"] for c in choices))
        if r["entry"] is None:
            continue
        def admissible(c):
            if any(c[k]<b[k] for k in ("n","active","floor","strong")):
                return False
            if b["pitch_tail"] is not None and c["pitch_tail"]>b["pitch_tail"]+1.e-10:
                return False
            if b["motion"]["tail_frames"] == 15 and c["motion"]["tail"]>b["motion"]["tail"]+1.e-10:
                return False
            for arm in ARMS:
                x,y = b["motion"][arm], c["motion"][arm]
                if y["rapid"]>x["rapid"] or abs(y["speed"]/x["speed"]-1)>.05:
                    return False
                if y["jerk_per_speed"]>x["jerk_per_speed"]:
                    return False
            return True
        indexes = [i for i,c in enumerate(choices) if admissible(c)]
        assert 0 in indexes
        best = min(indexes, key=lambda i: choices[i]["motion"]["measured"]["jerk_per_speed"])
        legal.append(dict(seed=r["seed"], index=best, admitted=len(indexes)))
    selected = [pick(r,v["index"]) for r,v in zip((x for x in rows if x["entry"] is not None),legal,strict=True)]
    return dict(max_powers=sum(powers), improved=sum(v["index"]!=0 for v in legal), slots=legal,
                guarded_motion=motion_stats(selected))


def compare(rows, fixed=None):
    stats = [metrics(rows, k) for k in range(len(motor.GRID))]
    for i,s in enumerate(stats):
        s["checks"] = checks(stats[0],s)
        s["rank"] = ranking(stats,i)
        s["passed"] = not any(s["rank"][:3])
    if fixed is None:
        candidates = [i for i,(mode, _, r) in enumerate(motor.GRID) if mode=="common" and r>0]
        fixed = min(candidates, key=lambda i: stats[i]["rank"])
    _, gain, rhythm = motor.GRID[fixed]
    match = dict(join=0, selected=fixed, independent=motor.GRID.index(("axis",gain,rhythm)),
                 ordinary=motor.GRID.index(("common",gain,0.)))
    return dict(stats=stats, ceiling=ceiling(rows), match=match)


def save(path, data):
    raw = json.dumps(data, separators=(",",":"), allow_nan=False, default=lambda x:x.tolist()).encode()
    with path.open("xb") as f:
        f.write(gzip.compress(raw, mtime=0))


def main(repeat=False):
    assert digest(ROOT/"PROTOCOL.md") == PROTOCOL
    files = [Path(__file__), ROOT/"PROTOCOL.md", pair.run.CPP, *pair.run.sources(),
             *(Path(x.__file__) for x in (archive, motor, earlier, pair, pair.run, pair.common, pair.fit,
                                           pair.fit.timing, pair.fit.law, pair.run.fit.prev,
                                           verifier, verifier.quality, verifier.quality.motion_quality))]
    fixed = None
    if repeat:
        lock = ROOT/"REPLICATION.md"
        saved = pair.read(DEV)
        fixed = saved["match"]["selected"]
        assert digest(DEV) in lock.read_text() and f"index {fixed}" in lock.read_text()
        assert films.src.pins(list(map(Path,saved["pins"]))) == saved["pins"]
        files.extend([lock, DEV])
    rows = []
    with runtime() as (play, sim):
        for item in records(files, repeat):
            rows.append(episode(*item,play,sim))
            if len(rows)%8 == 0:
                print(len(rows),round(pair.cpu(),2),flush=True)
    assert len(rows) == (24 if repeat else 96)
    out = compare(rows,fixed)
    pins = films.src.pins(files)
    for k in out["match"].values():
        s = out["stats"][k]
        print(k,motor.GRID[k],s["n"],s["rank"],s["checks"],s["changes"],flush=True)
    print("ceiling",out["ceiling"]["improved"], "cpu",pair.cpu(),flush=True)
    save(TEST if repeat else DEV, dict(**out, grid=motor.GRID, rows=rows, pins=pins, cpu=pair.cpu()))


if __name__=="__main__":
    if sys.argv[1:] not in (["development"],["replication"]):
        raise SystemExit("Specify development or replication")
    main(sys.argv[1]=="replication")
