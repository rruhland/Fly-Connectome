"""CL1948. Compare incompatible shoulder response hypotheses on public trajectories."""
import csv
from dataclasses import dataclass, replace
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import lsq_linear

from . import directional_response as old

ROOT = Path("artifacts/cl1948_shoulder_support")
CLOCKS = ("nominal", "dated", "earlier", "later")
MODES = ("pooled", "signed", "nonnegative", "coupled", "other", "pulse", "history", "average")


@dataclass(frozen=True)
class Tape:
    key: int
    u: np.ndarray
    q: np.ndarray
    read: np.ndarray
    ack: np.ndarray


def data():
    tapes, _, _, pins, _ = old.desk.inputs()
    raw = subprocess.check_output(["git", "show", old.desk.SOURCE])
    assert sha256(raw).hexdigest() == pins[old.desk.SOURCE]
    records = list(csv.DictReader(StringIO(raw.decode())))
    rows = []
    for i, t in enumerate(tapes, 41):
        items = [r for r in records if int(r["id"]) == i]
        read = np.array([float(r["read_ms"]) for r in items])
        latency = np.array([sum(float(r[k]) for k in ("sense_ms", "choose_ms", "convert_ms", "ack_ms"))
                            for r in items])
        ack = (read+latency)[:-1]
        assert (ack < read[1:]).all() and (read[:-1] <= ack).all()
        rows.append(Tape(i, t.u, t.q[:, 0], read, ack))
    return rows, pins[old.desk.SOURCE]


def basis(row, clock):
    n = len(row.u)
    if clock == "nominal":
        age = np.subtract.outer(np.arange(n), np.arange(n))+.04
    else:
        offset = {"dated": 25., "earlier": 20., "later": 30.}[clock]
        age = .03*(row.read[1:, None]-row.ack[None]-offset)
    age = np.clip(age, 0., 9.)
    return np.maximum(0., 1.-abs(age[..., None]-np.arange(1, 10)))


def design(row, clock, mode, base):
    """All joint command effects vanish before issue. Only the own-axis plateau persists."""
    if mode not in MODES:
        raise ValueError(mode)
    b = basis(row, clock)
    u = row.u
    opening = np.cumsum(u[:, 0] > 0) == 0
    x = []
    blocks = []
    for j in range(3 if mode in ("coupled", "other") else 1):
        minus, plus = np.minimum(u[:, j], 0.), np.maximum(u[:, j], 0.)
        if mode == "pooled":
            cols = [u[:, j]]
        elif mode == "history":
            cols = [minus*opening, plus, minus*(~opening)]
        else:
            cols = [minus, plus]
        for v in cols:
            x.append(np.einsum("ijk,j->ik", b[:, :, :8], v))
            blocks.append(j)
    fixed = np.einsum("ijk,j,k->i", b, u[:, 0], base)
    if mode == "pulse":
        x.append(np.eye(len(u), 8))
        blocks.append(-1)
    penalty = np.repeat([2. if j < 0 else 8. for j in blocks], 8)
    low = np.full(len(penalty), -np.inf)
    if mode in ("nonnegative", "other", "pulse"):
        low[:16] = -np.tile(base[:8], 2)
    return np.column_stack(x), fixed, penalty, low


def fit(rows, base, clock, mode):
    if mode == "average":
        return np.mean([r.q[1:9] for r in rows], axis=0)
    matrices = [design(r, clock, mode, base) for r in rows]
    _, _, penalty, low = matrices[0]
    x = np.vstack([a[0] for a in matrices]+[np.diag(penalty)])
    y = np.concatenate([r.q[1:]-a[1] for r, a in zip(rows, matrices, strict=True)]+[0.*penalty])
    result = lsq_linear(x, y, bounds=(low, np.inf), method="bvls")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def predict(row, base, clock, mode, w):
    if mode == "average":
        return w.copy()
    x, fixed, _, _ = design(row, clock, mode, base)
    return fixed+x@w


def isolated(row, axis):
    """Diagnostic input with only one joint command. Never returned to an actor."""
    u = np.zeros_like(row.u)
    if axis is not None:
        u[:, axis] = row.u[:, axis]
    return replace(row, u=u)


def grade(row, p):
    truth = row.q[1:len(p)+1]
    delta = np.diff(p, prepend=0.)
    measured = np.diff(truth, prepend=0.)
    err = abs(p-truth)
    return dict(early=abs(delta[:5]-measured[:5]).mean(), opposite=err[2:4].mean(),
                third=delta[2], sign=np.sign(delta[2]) == np.sign(measured[2]),
                rounded=np.sign(np.floor(p[2]+.5)-np.floor(p[1]+.5)) == np.sign(measured[2]),
                q3=p[2], q4=p[3], step3=measured[2],
                **(dict(late=err[8:].mean(), all=err.mean()) if len(p) > 8 else {}))


def batch(rows, train, base, clock, mode, grouped):
    out, fits = [], {}
    for r in rows:
        group = int(r.u[0, 0]) if grouped else 0
        if group not in fits:
            known = [item for item in train if not grouped or item.u[0, 0] != group]
            assert not any(item.key == r.key for item in known)
            w = fit(known, base, clock, mode)
            fits[group] = dict(keys=[t.key for t in known], w=w)
        w = fits[group]["w"]
        p = predict(r, base, clock, mode, w)
        tests = {str(axis): predict(isolated(r, axis), base, clock, mode, w)[:4]
                 for axis in (0, 1, 2, None)}
        out.append(dict(id=r.key, group=group, p=p, test=tests, score=grade(r, p)))
    return dict(records=out, fits=fits)


def describe(batches):
    report = {}
    for mode, b in batches.items():
        records = b["records"]
        summary = {}
        for k in records[0]["score"]:
            x = np.array([v["score"][k] for v in records])
            summary[k] = x.sum() if k in ("sign", "rounded") else x.mean()
            if k in ("early", "opposite"):
                delta = x-np.array([v["score"][k] for v in batches["signed"]["records"]])
                summary[k+"_worst_extra"] = max(np.delete(delta, i).mean() for i in range(len(x)))
        for a in ("0", "1", "2", "None"):
            summary["isolated_"+a] = np.mean([r["test"][a][2] for r in records])
        report[mode] = summary
    return report


def pairs(rows, n):
    out = []
    for i, a in enumerate(rows):
        for b in rows[i+1:]:
            match = np.all(a.u[:n] == b.u[:n], axis=0)
            if not match[0]:
                continue
            out.append(dict(ids=[a.key, b.key], changed=np.flatnonzero(~match),
                            q3=[a.q[3], b.q[3]], q4=[a.q[4], b.q[4]],
                            delta3=[a.q[3]-a.q[2], b.q[3]-b.q[2]],
                            timing3=[a.read[3], b.read[3]],
                            max_gap=abs(a.u[:n]-b.u[:n]).max(axis=0)))
    return out


def run():
    rows, digest = data()
    base = np.array(json.loads(old.BASE.read_bytes())["gain"])[0]
    result = dict(digest=digest, base=base,
                  observed=[dict(id=r.key, u=r.u, q=r.q, read=r.read, ack=r.ack) for r in rows],
                  matches={str(n): pairs(rows, n) for n in (1, 2, 3, 4)}, comparisons={})
    summary = {}
    for label, train, test in (("chronological", rows[:10], rows[10:]), ("grouped", rows, rows)):
        result["comparisons"][label], summary[label] = {}, {}
        for clock in CLOCKS:
            batches = {k: batch(test, train, base, clock, k, label == "grouped") for k in MODES}
            summary[label][clock] = describe(batches)
            result["comparisons"][label][clock] = batches
    witness = old.archive()[0]["predictions"]["signed"]
    for y, row in zip(witness, result["comparisons"]["chronological"]["nominal"]["signed"]["records"],
                      strict=True):
        np.testing.assert_allclose(y[:, 0], row["p"], atol=1.e-10)
    return result, summary
