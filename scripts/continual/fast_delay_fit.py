"""CL1878. Paired perturbations on earlier simulated offers only."""
import argparse
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

import numpy as np

from . import fast_delay as motor, rebound_drive_fit as fit
from .rebound_drive_fit import pair, prize, study

ROOT = Path("artifacts/cl1878_fast_delay")
PLAN = ROOT/"PROTOCOL.md"
HPP = Path(__file__).with_name("fast_delay.hpp")
CPP = pair.run.CPP
FIT = ROOT/"practice.json"
SHAPE = Path("artifacts/cl1821_early_load/results.json")
PINS = {PLAN: "d8a31578ed2dd72758be88f68e755fb361f4f52dd4b5414694a699b9f2d7a3a6",
        fit.CACHE: "e9cccfdfa67705952f7dcf5ea319a8f3b1b325e836d0e660b8725ac47c8ba9fb",
        CPP: "90e98f598c5a7f9cfb3bd888ec3725439daf20742aabff7380a31e5242710b71",
        SHAPE: "37274b2c25a1f0c46285dbdab091cefe223ab5e0e62e7f6231bcfcb964d65a82"}


def pins(*extra):
    paths = [*PINS, HPP, Path(__file__), *extra,
             *(Path(m.__file__) for m in (fit, motor, pair, pair.common, pair.run, pair.fit,
                 pair.run.fit.prev, pair.common.base.motion, study.PLAYER.fit, prize, fit.replay,
                 fit.replay.verifier, fit.replay.verifier.quality, pair.fit.law, pair.fit.timing)),
             *pair.run.sources()]
    result = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest()
              for p in paths}
    for p, expected in PINS.items():
        if result[str(p.resolve().relative_to(Path.cwd()))] != expected:
            raise ValueError(p)
    return result


def check(path, data, record):
    blob = json.dumps(data, default=lambda x: x.tolist(), allow_nan=False, indent=2).encode()+b"\n"
    if record:
        with path.open("xb") as f:
            f.write(gzip.compress(blob, mtime=0) if path.suffix == ".gz" else blob)
    else:
        raw = path.read_bytes()
        if (gzip.decompress(raw) if path.suffix == ".gz" else raw) != blob:
            raise ValueError(path)
    print(path, "CPU", round(process_time(), 3), flush=True)


def source():
    """Patch only the observer and the unused terms of the public rate readout."""
    text = CPP.read_text()
    for a, b in (
        ("struct Controller {", HPP.read_text()+"\nstruct Controller {\n    FastDelay local;"),
        ("if(seen && learning!=2) model.learn(du,change);",
         """if(seen && x && int(x[9])!=8) local.receive(model.w,du,change);
        if(seen && learning!=2) model.learn(du,change);"""),
        ("if(receipt){receipt[i]=b;receipt[i+3]=q[i];}",
         "if(receipt){receipt[i]=local.d[i];receipt[i+3]=local.r[i];}"),
        ("+a[7]*clamp(error[i]/(2*tick),-2.,2.)\n                +a[8]*h+a[9]*v[i]*h/8.+a[10]*u[i]*h/24.;",
         "+local.rate(i,a,u[i],v[i]);")):
        if text.count(a) != 1:
            raise ValueError("Unexpected inherited implementation")
        text = text.replace(a, b)
    return text


@contextmanager
def runtime():
    with TemporaryDirectory() as folder:
        path = Path(folder)/"local.cpp"
        path.write_text(source())
        with patch.object(pair.run, "CPP", path), pair.runtime() as engines:
            yield engines


def response(p, variant):
    """Evaluator-only perturbation after the ordinary preparation."""
    result = p.copy()
    s = result[31:58].reshape(3, 9)
    if variant in ("delay", "one"):
        a = s[:1] if variant == "one" else s
        a[:, 1:8] = a[:, :7].copy()
        a[:, 0] = 0.
    elif variant in ("signed", "blank"):
        shape = json.loads(SHAPE.read_bytes())["calibration"]
        s[0] = np.array(shape["signed" if variant == "signed" else "delay"]["normalized"][0])*s[0, -1]
    elif variant != "ordinary":
        raise ValueError(variant)
    np.testing.assert_allclose(result[39:58:9], p[39:58:9], rtol=0., atol=1.e-12)
    return result


def prepare(e, variant):
    p = response(e["p"][0], variant)
    return dict(e, p=[p], basis=study.PLAYER.fit.basis(e),
                times=[pair.fit.timing.desynchronize(p, z) for z in (0,-6,6)])


def evaluate(batch, w, mode, play, sim):
    scores = []
    for e in batch:
        x = motor.policy(e["x"], e["basis"], w, [mode]*len(w))
        p, = e["p"]
        u, q = play(p, e, x, np.repeat(e["state"][None], len(w), axis=0))
        pair.common.validate(e, u)
        if e["rules"]["i"] % 3 == 0:
            np.testing.assert_array_equal(u[0], e["tape"])
        h = np.stack([sim(body, u, e["setup"]) for body in e["times"]])
        gain, n, floor = prize.award(h, e["deadline"])
        v, z, _, time = np.moveaxis(h[:, :, 1:, :4], -1, 0)
        m = np.minimum((v-.05)/.05, (z-.045)/.018)
        soft = np.cumprod(np.clip(.5+m, 0., 1.)*(time < e["deadline"]), axis=2).sum(2).mean(0)
        cost, turns, issued, tail = pair.common.base.motion.motion(e, q, u)
        dv = np.diff(u[:, e["r"]["start"]-1:e["stop"], 1:4], axis=1, n=3)
        jerk = (dv**2).mean((1, 2)) if dv.shape[1] else np.zeros(len(w))
        value = gain+.45*(soft-soft[0])-(cost-cost[0])-.06*(jerk-jerk[0])
        scores.append(np.stack([value, n, floor, turns, issued, tail]))
    return np.sum(scores, axis=0)


def learn(batch, mode, play, sim):
    rng = np.random.default_rng(187801)
    center = best = np.zeros(12)
    sigma = np.ones(12)
    log = []
    for epoch in range(20):
        noise = rng.normal(size=(12,12))*sigma
        w = np.vstack([np.zeros(12), best, center, center+noise, center-noise]).clip(-12., 12.)
        values = evaluate(batch, w, mode, play, sim)
        order = np.argsort(-values[0, 1:], kind="stable")+1
        elite = w[order[:5]]
        best = elite[0]
        center = .25*center+.75*elite.mean(0)
        sigma = np.maximum(.06, .6*sigma+.4*elite.std(0))
        log.append(dict(landing=values[:, 0], best=values[:, order[0]]))
        if epoch % 5 == 4:
            print(mode, epoch+1, log[-1], "CPU", round(process_time(), 2), flush=True)
    return dict(w=best, log=log)


def practice():
    source_pins = pins()
    batch = [prepare(e, ("ordinary", "delay", "one")[e["rules"]["i"] % 3])
             for e, r in fit.batch() if e["frames"]]
    with runtime() as (play, sim):
        models = {k: learn(batch, k, play, sim) for k in ("fast", "fixed")}
    return dict(pins=source_pins, seeds=[e["rules"]["seed"] for e in batch], models=models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    check(FIT, practice(), parser.parse_args().record)
