"""CL1752. Targeted simulation with recorded-motion uncertainty and a cold mean."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import prior_challenge as study
from .prior_challenge import primary, ROOT


EXTENSION = "8eca421b617388588acad44d9753d51d421940118856a35bdf055e589745fa8b"
PRIMARY = "f2696c814387333f52b26a3ed78ad9dff3e3324454fd7f096e5bd5877ef489bc"
CASES = ((12, "table"), (12, "frozen"), (7, "table"))


def shape(initial, mode, prior, constants):
    """Only the shape of the broad covariance enters the public Ready update."""
    from . import table_observer as source

    u, q = primary.ready(initial)
    raw = source.source.prior({}, "cold")
    mean = np.array(raw["mean"]).reshape(3, 8)
    matrix = prior[24:].reshape(24, 24)
    variance = np.array([matrix[k:k+8, k:k+8] for k in (0, 8, 16)])
    variance *= (32 * primary.STEP**2 / np.trace(variance, axis1=1, axis2=2))[:, None, None]
    model = source.train.condition(u, q, mean, variance)
    return np.r_[model.ravel(), np.array(raw["P"]).ravel()]


def path(index, mode):
    actor = "shape" if mode == "table" else "fixed"
    return ROOT / f"{actor}-{index}.json.gz"


def generate(index, mode):
    from . import table_observer as source

    assert (index, mode) in CASES
    assert sha256((ROOT / "EXTENSION.md").read_bytes()).hexdigest() == EXTENSION
    assert not path(index, mode).exists()
    receipts, log = [], []
    with (patch.object(source, "path", path), patch.object(source, "state", shape),
          source.condition(index, mode, receipts, log) as ctx):
        ctx.play.generate(index % 4)
    assert len(receipts) == len(log) == 1
    with (ROOT / f"receipt-{index}-{mode}.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(dict(receipts=receipts, log=log),
                                         allow_nan=False).encode(), mtime=0))
    row, = json.loads(gzip.decompress(path(index, mode).read_bytes()))
    print(index, mode, row["seed"], len(row["contacts"]), source.base.gap.job.base.cpu(), flush=True)


def check():
    from . import table_observer as source, table_observer_score as audit, readiness_margin as archive

    anchor = ROOT / "results.json.gz"
    assert sha256(anchor.read_bytes()).hexdigest() == PRIMARY
    z = json.loads(gzip.decompress(anchor.read_bytes()))
    files = [anchor, ROOT / "EXTENSION.md", Path(__file__), *map(Path, z["pins"]),
             *(Path(m.__file__) for m in (audit, audit.study, audit.check, audit.check.check,
                                           audit.check.job.law, audit.baseline, audit.repeat, audit.stop))]
    w = np.array(json.loads(source.run.BASE.read_bytes())["models"]["free"]["w"])
    proof = []
    with source.train.fit.runtime() as (play, sim):
        for i, m in CASES:
            f, rec = path(i, m), ROOT / f"receipt-{i}-{m}.json.gz"
            files.extend([f, rec])
            row, = json.loads(gzip.decompress(f.read_bytes()))
            original = z["blocks"][i]
            for a, name in zip(primary.ready(row), ("ready_u", "ready_q"), strict=True):
                np.testing.assert_array_equal(a, original[name])
            assert row["seed"] == original["seed"]
            state = study.states(source, row, source.learned())[study.ROLES.index("shape")]
            np.testing.assert_array_equal(state, shape(row, m, source.run.start(1)[0], None))
            linked = audit.verify([row], m, state)
            p = np.array(original["params"])
            film = study.film(i, p, row, m, archive.sim)
            example = source.train.films.film.example(film, row, "recent", w)
            x = source.train.fit.baseline(example)[None]
            u, q = play(p, example, x, state[None].copy(), learning="fixed" if m == "frozen" else "carry")
            np.testing.assert_array_equal(u[0], example["tape"])
            saved = np.array([t["encoder"] for t in row["trace"][16:]]) / primary.STEP
            np.testing.assert_array_equal(np.floor(q[0]/primary.STEP+.5), saved)
            source.train.fit.motor.check_commands(example, u)
            setup = source.train.fit.law.calibration("constant", p[109], 2., 0.)
            grades = []
            for t in range(-6, 7):
                h = sim(source.train.fit.timing.desynchronize(p, t), u, setup)
                if not t:
                    np.testing.assert_allclose(h[0, h[0, :, 3] > 0, :5], film["expected"], rtol=0, atol=1.e-7)
                grades.append([int(source.run.fit.prev.count(h, example["deadline"], mm)[0])
                               for mm in (45, 50)])
            divergence = {}
            for actor in ("cold", "table"):
                for target in (actor, "shape"):
                    old = original[actor]["pitch"][study.ROLES.index(target)]
                    changed = np.flatnonzero((u[0, :, 1:4] != old).any(axis=1))
                    divergence[f"{actor}-{target}"] = int(changed[0]-film["start"]) if len(changed) else None
            turns, issued, tail = source.train.motion.motion(example, q, u)[1:]
            proof.append(dict(index=i, frozen=m == "frozen", seed=row["seed"], proof=linked,
                              grades=grades, divergence=divergence, turns=int(turns[0]),
                              issued=int(issued[0]), tail=float(tail[0])))
            print(proof[-1], flush=True)
    with (ROOT / "coupled.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(dict(pins=source.base.src.pins(files), proof=proof),
                                         allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        generate(*CASES[int(sys.argv[1])])
