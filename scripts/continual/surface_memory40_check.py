"""Prequential transfer at measured impacts. Run on the named data repository only."""
import json
from hashlib import sha1, sha256
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import surface_memory40 as motor

ROOT = Path("artifacts/cl2040_surface_memory")
SOURCE = "https://github.com/gossardt/tt_rackets/tree/159c6f040dd7832570b537b3b5fd00a97fc28c15"
LOCK = ROOT/"lock.json"
HEAD = ("racket_angle,traj_dir,spin_before_x,spin_before_y,spin_before_z,spin_after_x,"
        "spin_after_y,spin_after_z,v_in_x,v_in_y,v_in_z,v_out_x,v_out_y,v_out_z")
PAIRS = [(1, 10), (2, 6), (3, 5), (4, 8), (7, 9)]
NAMES = motor.Learner.labels + ("with_spin", "tangent", "tangent_with_spin")


def pins(inputs):
    return {str(p): sha256(Path(p).read_bytes()).hexdigest() for p in inputs}


def read(folder, name):
    directory = Path(folder) / "data" / name
    values, stamps, events = {}, {}, []
    for i in range(1, 11):
        file = directory / f"racket_{i:02}.csv"
        raw = file.read_bytes()
        if raw.splitlines()[0].decode() != HEAD:
            raise ValueError("unexpected CSV schema")
        rows = np.loadtxt(file, skiprows=1, delimiter=",")
        assert np.isfinite(rows).all() and rows.shape[1] == 14
        assert (rows[:, 10] < 0.).all() and (rows[:, 13] > 0.).all()
        values[i] = rows[:, [8, 10, 11, 13, 3]] * [1., -1., 1., 1., 1.]
        path = str(file.relative_to(folder))
        stamps[path] = dict(sha256=sha256(raw).hexdigest(), n=len(rows),
                         git=sha1(b"blob %d\x00" % len(raw)+raw).hexdigest())
        events.extend(tuple(r) for r in rows[:, 2:])
    return values, stamps, events


def order(a, b, counts):
    ia, ib = 0, 0
    while ia < counts[a]:
        for k in range(min(16, counts[a]-ia)):
            yield a, ia+k, k
        ia += 16
        if ia >= counts[a]:
            break
        for k in range(min(12, counts[b]-ib)):
            yield b, ib+k, k
        ib += 12
        if ib > counts[b] and ia < counts[a]-16:
            raise ValueError("insufficient intervening impacts")


def stream(curves, test, a, b):
    observer = motor.Learner(curves)
    replay = motor.Learner(curves)
    data = []
    counts = {k: len(v) for k,v in test.items()}
    history = []
    for key, j, k in order(a, b, counts):
        x, s, y, z, w = test[key][j]
        pred, m = observer.read(x, s)
        history.append((x, s, z, pred, m))
        observer.observe(x, s, z)
        if key == a:
            nz, nx = curves.instrument(x, s, w)
            # Grader only. The main learner cannot read w, key, segment, or row number.
            errors = np.r_[pred-z, nz-z, m-y, nx-y]
            data.append([a, b, j, k, s, *errors])
    # Reissue through a separate object with just the pre- and post-speed messages.
    for x,s,z,pred,m in history:
        again, drift = replay.read(x, s)
        np.testing.assert_array_equal(again, pred)
        assert drift == m
        replay.observe(x, s, z)
    assert len(data) == counts[a]
    return data, len(history)


def scores(d):
    e = d[:, 5:]
    out = {"n": len(e)}
    base, here = abs(e[:, 5]), abs(e[:, 0])
    for i,key in enumerate(NAMES):
        v = e[:, i]
        out[key] = dict(mae=float(np.mean(abs(v))), rmse=float(np.mean(v*v)**.5),
                  improved=int(np.sum(abs(v)>here)), worse=int(np.sum(abs(v)<here)))
    out["saved_vs_frozen"] = float(np.sum(base-here))
    return out


def groups(d):
    j,k = d[:, 2:4].T
    return {key: scores(d[q]) for key,q in dict(
        all=j>=0, first=j==0, fresh_2_4=(j>0)&(j<=3), fresh_5_16=(j>=4)&(j<16),
        early_block=j<16, switch=(j>=16)&(k==0), second=k==1,
        third_fourth=(k==2)|(k==3), remainder=k>=4, recurring=j>=16,
        return_2_4=(j>=16)&(k>=1)&(k<=3), return_after_1=(j>=16)&(k>=1),
        after_1=k>=1, low=d[:,4]<6., high=d[:,4]>=8.).items() if q.any()}


def wins(row):
    return row["recall"]["mae"] < min(row[k]["mae"] for k in ("frozen","slow","fast","global"))


def evaluate(train, test):
    records, count, fits = [], 0, []
    test = {k: np.random.default_rng(2040000+k).permutation(v) for k,v in test.items()}
    for a,b in PAIRS:
        curves = motor.Curves([v for k,v in train.items() if k not in (a,b)])
        fits.append(dict(excluded=[a,b], scale=curves.scale, spread=curves.spread,
                         constant=curves.constant, mean=curves.weights.tolist()))
        for main, other in ((a,b), (b,a)):
            values, n = stream(curves, test, main, other)
            records.extend(values)
            count += n
    d = np.array(records)
    full = groups(d)
    single = {a: scores(d[d[:,0]==a]) for a in range(1,11)}
    pairs = {str(a)+"+"+str(b): scores(d[np.isin(d[:,0],[a,b])]) for a,b in PAIRS}
    omitted = groups(d[~np.isin(d[:,0], PAIRS[0])])
    accepted = wins(full["all"]) and wins(full["after_1"]) and sum(map(wins, pairs.values())) >= 3
    row = full["return_after_1"]
    recall = row["recall"]["mae"] < row["forget"]["mae"]
    return dict(primary=full, excluding_first_pair=omitted, surfaces=single, pairs=pairs,
        fits=fits, forecasts_reissued=count, useful=accepted, recurrence=recall,
        speeds=[float(min(d[:,4])), float(max(d[:,4]))])


def lock(folder):
    train, meta, events = read(folder,"train")
    assert len(events) == 6490
    plan = pins([Path(__file__).relative_to(Path.cwd()), Path(motor.__file__).relative_to(Path.cwd()),
                 ROOT/"PROTOCOL.md", Path("tests/test_surface_memory40.py")])
    with LOCK.open("x") as f:
        json.dump(dict(pins=plan, source=SOURCE, training=meta), f, indent=2)
        f.write("\n")


def run(folder):
    t = process_time()
    data = json.loads(LOCK.read_bytes())
    assert pins(data["pins"]) == data["pins"]
    train, training, prep = read(folder, "train")
    assert data["training"] == training
    test, checksums, rows = read(folder,"test")
    assert len(rows) == 1623
    repeats = dict(train=len(prep)-len(set(prep)), test=len(rows)-len(set(rows)),
                   shared=len(set(prep) & set(rows)))
    result = evaluate(train, test)
    for k,r in result["primary"].items():
        print(k,r["n"],*[round(r[key]["mae"],4) for key in NAMES])
    print(repeats, result["useful"], result["recurrence"])
    output = dict(result, duplicates=repeats, test=checksums, cpu=process_time()-t,
                  pins=pins([*data["pins"], LOCK]))
    with (ROOT/"summary.json").open("x") as f:
        json.dump(output, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    {"lock":lock, "run":run}[sys.argv[1]](sys.argv[2])
