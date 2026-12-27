"""CL1937. Diagnostic perturbation timing, never used to choose commands."""
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import scipy.special  # Initialize before the archived simulator import chain.
from . import rate_exchange_score as first
from .rate_exchange_score import pair, ROOT, test, later, audit, training, arm, sessions, films

PLAN = ROOT/"TRIGGER.md"
RESULT = ROOT/"trigger.json.gz"
MODES = ("original", "delay", "confirm", "zero")


def edit(text, key, alternative):
    if text.count(key) != 1:
        raise ValueError("Unexpected simulation source")
    return text.replace(key, alternative)


def transform(text, mode, drive):
    """Change only the movement-disturbance trigger. Preserve the limiter."""
    if mode not in MODES:
        raise ValueError("Unknown simulated disturbance")
    if mode in ("original", "zero"):
        return text
    read = "t" if drive else "j"
    fn = "u" if drive else "issued"
    axis = 0 if drive else 1
    delta = "d" if drive else "delta"

    def pos(back):
        at = read if not back else f"{read}-{back}"
        return f"{fn}({at},{axis})"

    old = f"double {delta}={pos(0)}-{pos(1)};"
    if mode == "delay":
        return edit(text, old, f"double {delta}={pos(1)}-{pos(2)};")
    # A first unchanged write alone does not end a previous movement.
    # The preceding shoulder read is already available. A second zero
    # or reversal confirms the stop. A continuation retains the excursion.
    key = f"if({delta}*travel<=0)"
    return edit(text, key, f"if({delta}*travel<0 || ({delta}==0 && {pos(1)}=={pos(2)}))")


def crossed(text):
    """Compute each tape's disturbance clock from its immediate sibling only."""
    for key, value in (
        ("const double* u,int len", "const double* u,const double* sibling,int len"),
        ("simulate(s,u+i*5*len,len", "simulate(s,u+i*5*len,u+(i^1)*5*len,len"),
        ("double delta=issued(j,1)-issued(j-1,1);",
         "double delta=sibling[5*j+1]-(j?sibling[5*(j-1)+1]:s.origin[1]);"),
    ):
        text = edit(text, key, value)
    return text


@contextmanager
def runtime(mode):
    with TemporaryDirectory() as folder:
        cpp = Path(folder)/"plant.cpp"
        cpp.write_text(transform(pair.run.CPP.read_text(), mode, True))
        source = transform(pair.probe(), mode, False)
        with (patch.object(pair.run, "CPP", cpp), patch.object(pair, "probe", lambda: source),
              pair.runtime() as model):
            yield model


def attribution(records):
    data = []
    text = crossed(pair.probe())
    with patch.object(pair, "probe", lambda: text), pair.runtime() as (_, sim):
        for panel, role, row, e, _ in records:
            if role != "mixed" or not row.get("winners"):
                continue
            p, = e["p"]
            for j, w in enumerate(row["winners"], 1):
                t, change = row["times"][w], row["shifts"][w]
                cmd = np.repeat(e["tape"][None], 6, axis=0)
                # Pairs 00, 01, 11. Sorted results 00, 01, 10, 11
                # mean original/original, original/changed etc.
                cmd[3:, t, 1:4] += change
                keep = [0, 2, 3, 4]
                h = sim(p, cmd, e["setup"])[keep, :6, :5]
                low, high = pair.common.grade(sim, e, cmd)
                low, high = low[:, keep].T, high[:, keep].T
                for key, values in (("hits", h), ("low", low), ("high", high)):
                    np.testing.assert_array_equal(values[[0, 3]], np.array(row[key])[[0, j]])
                data.append(dict(panel=panel, seed=row["seed"], law=row["law"], t=t, shift=change,
                                 low=low, high=high, hits=h, robust=row["robust"][j]))
    return data


def inputs(files):
    old = pair.read(first.RESULT)["study"]
    out = []
    for panel, path, ctx in (("CL1916", test.RESULT, nullcontext()), ("CL1925", later.RESULT, later.active())):
        with ctx:
            for role in ("mixed", "rehearsal"):
                entries = first.rows(files, path, role)
                for item, row in zip(entries, old[panel], strict=True):
                    i, law, e, film, ref = item
                    assert row["i"] == i and row["seed"] == film["seed"] and row["law"] == law
                    with patch.object(audit, "distill", test.distill):
                        x, = audit.readout(e, role)
                    e["reference"] = ref
                    out.append((panel, role, row, e, x))
    return out


def probe(e, x, mode, play, sim, original):
    p = e["p"][0].copy()
    if mode == "zero":
        p[106] = 0.
    start, stop = e["r"]["start"], e["stop"]
    # Retain the last issued command for another 500 ms even on truncated films.
    t = len(e["tape"])
    pad = max(0, stop+16-t)
    record = dict(e, p=[p], tape=np.pad(e["tape"], ((0, pad), (0, 0)), mode="edge"))
    choices = [play(p, record, x[None], e["state"][None].copy(), learning=k)
               for k in ("carry", "fixed")]
    u, q = (np.vstack(v) for v in zip(*choices))
    pair.common.validate(e, u[:, :t])
    if original is None:
        np.testing.assert_array_equal(u[0, :t], e["tape"])
        np.testing.assert_array_equal(u[1, :t, 1:4], e["reference"]["fixed"]["pitch"])
    else:
        orig_u, orig_q = original
        changed = (np.floor(q/arm.STEP+.5) != np.floor(orig_q/arm.STEP+.5)).any(2)
        assert ((u == orig_u).all(2) | np.maximum.accumulate(changed, axis=1)).all()
    # Impose the original commands for the same active and expiry period.
    cmd = np.concatenate([u, record["tape"][None]])
    low, high = pair.common.grade(sim, record, cmd[:, :t])
    if original is None:
        for j, ref in enumerate([e["reference"], e["reference"]["fixed"]]):
            np.testing.assert_array_equal(low[:, j], ref["shifts"])
            np.testing.assert_array_equal(high[:, j], ref["upper"])
    movement = None
    if start is not None:
        full = np.stack([arm.measured(p, tape)[:-1] for tape in u])
        if mode in ("original", "zero"):
            np.testing.assert_allclose(full[:, :, 1:4], q, rtol=0, atol=1.e-8)
        full[:, :, 1:4] = q
        metrics = []
        for a in (u*arm.STEP, full):
            active = a[:, start-1:stop+1]
            metrics.extend((training.turns(active), *training.roughness(active)))
        metrics.append(np.linalg.norm(np.diff(full[:, stop:stop+16], axis=1), axis=2).sum(1))
        movement = np.array(metrics).T
    changed = (cmd[:, :t] != cmd[2, :t]).any(2).sum(1)
    receipt = dict(low=low.T, high=high.T, motion=movement, changed=changed)
    return (u, q), receipt


def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == "c4b2123de89baf5061ed375f9d1772b77cad4f54173e2553804c7e10c88d7b0e"
    files = [PLAN, first.RESULT, Path(first.__file__), Path(__file__), pair.run.CPP]
    records = inputs(files)
    cross = attribution(records)
    print("Crossed", len(cross), pair.cpu(), flush=True)
    details = [dict(panel=panel, role=role, i=row["i"], law=row["law"], seed=row["seed"])
               for panel, role, row, _, _ in records]
    original = [None]*len(details)
    for mode in MODES:
        with runtime(mode) as (play, sim):
            for j, (_, _, row, e, x) in enumerate(records):
                branch, details[j][mode] = probe(e, x, mode, play, sim, original[j])
                if mode == "original":
                    original[j] = branch
        print(mode, len(details), pair.cpu(), flush=True)
    sessions.base.write(RESULT, dict(rows=details, crossed=cross, pins=films.src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
