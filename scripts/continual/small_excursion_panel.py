"""CL2002. Independent simulated first offers, no fitted labels at inference."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import edge_return_panels as earlier
from . import small_excursion_trial as trial
from .small_excursion_trial import fit, live, c
from .small_excursion_setup import ROOT

NAMES = earlier.earlier.GROUPS
FITTED = earlier.earlier.FITTED
PULSE = ("observe", "wrong", "mean", "blind", "prior_move", "during_move")
MODES = (*PULSE, "prior", "lag", "fixed", "during", "transfer")
ROSTERS = {
    "pilot": (200205, 30, MODES),
    "first": (200240, 200, MODES),
    "bias": (200240, 60, ("observe", "blind", "prior", "during")),
    "coarse": (200240, 60, ("observe", "blind", "prior", "during")),
    "payload": (200240, 60, ("observe", "blind", "prior", "during")),
    "images": (200240, 10, ("observe", "blind", "prior", "during")),
}
LOCK = ROOT/"inputs.sha256"


def generate(name):
    seed, n, _ = ROSTERS[name]
    rng = np.random.default_rng(seed)
    groups = [NAMES[i%10] for i in range(n)]
    params = np.concatenate([earlier.earlier.make(rng, group, 1) for group in groups])
    if name == "payload":
        # Independent delay per axis and larger, slower bending response.
        r = np.random.default_rng(200244)
        fit.learn.delay(params, r.uniform(.35, .65, (n, 3, 1)))
        params[:, [128, 133]] *= .8
        params[:, [130, 135]] *= 1.35
    # Keep perturbations identical across roster prefixes.
    errors = np.concatenate([fit.learn.noise(np.random.default_rng(seed*100+i), 1,
                                              sigma=.36 if name=="coarse" else .10)
                             for i in range(n)])
    return groups, params, errors


def enroll(name):
    seed, n, _ = ROSTERS[name]
    groups, p, errors = generate(name)
    return dict(seed=seed, groups=groups, params=p, errors=errors,
                camera=[seed*100+i for i in range(n)],
                shifted=[i//10%3==1 for i in range(n)])


def encode(record):
    return json.dumps(record, allow_nan=False, default=lambda a: a.tolist(),
                      separators=(",", ":")).encode()


def save(path, record):
    with path.open("xb") as stream:
        stream.write(gzip.compress(encode(record), mtime=0))


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def pins():
    prev = live.ROOT/"inputs.sha256"
    files = set(Path("scripts/continual").glob("small_excursion*"))
    files.discard(Path("scripts/continual/small_excursion_report.py"))
    files.update((prev, ROOT/"PROTOCOL.md", ROOT/"PRACTICE.md", ROOT/"COMPARE.md",
                  fit.work.BANK, fit.learn.SCREEN, fit.path("constant"), fit.path("prediction"),
                  fit.ONLINE, ROOT/"roster.json.gz", ROOT/"pilot.json.gz"))
    for line in prev.read_text().splitlines():
        h, fname = line.split("  ", 1)
        p = Path(fname)
        if sha256(p.read_bytes()).hexdigest()!=h:
            raise ValueError(fname)
        files.add(p)
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in sorted(files))


def lock():
    save(ROOT/"roster.json.gz", {k:enroll(k) for k in ROSTERS if k!="pilot"})
    with LOCK.open("x") as out:
        out.write(pins())


def run(name):
    import cv2
    cv2.setNumThreads(1)
    t0 = process_time()
    if name!="pilot":
        if pins()!=LOCK.read_text():
            raise ValueError("Changed input")
        roster = load(ROOT/"roster.json.gz")[name]
        if encode(roster)!=encode(enroll(name)):
            raise ValueError("Roster changed")
    else:
        roster = enroll(name)
    modes = ROSTERS[name][2]
    agent = fit.policy()
    p = np.asarray(roster["params"])
    plain = c.Court(p)
    lag = c.Court(trial.changed_response(p))
    moved, encoder, u = trial.calibrations(p, np.asarray(roster["errors"]))
    prior = live.prior.player("curve").weights()
    observed = agent.calibrate(encoder, u)
    mean = agent.conditioned(agent.response.mean)[0]
    # Donor calibration completed in advance. No release results cross lanes.
    wrong = np.roll(observed, 3, axis=0)
    rows = {mode:[] for mode in modes}
    for i, params in enumerate(p):
        seed, shifted = roster["camera"][i], roster["shifted"][i]
        gate = "cross" if name=="images" else "paired"
        empty = live.render.empty(params, seed, seed, shifted) if gate=="paired" else None
        bias = np.deg2rad(1.5*(-1.)**(i+i//10)) if name=="bias" else 0.
        for mode in modes:
            weights = dict(observe=observed[i], wrong=wrong[i], mean=mean, transfer=observed[i],
                           prior_move=prior, prior=prior, lag=prior).get(mode, agent.default)
            court = moved if mode in PULSE else lag if mode=="lag" else plain
            learner = agent if mode in ("during", "during_move") else None
            row = trial.run(court.fork([i]), params[:5], seed, shifted, empty, weights,
                            updating=learner, bias=bias, gate=gate)
            rows[mode].append(row)
        if (i+1)%10==0 or name=="images":
            print(name, i+1, [sum(v["power"] for v in g) for g in rows.values()],
                  round(process_time()-t0, 2), flush=True)
    for key, g in rows.items():
        a = live.s.audit.summary(g)
        print(key, a["armed"], a["powers"], a["runs"], a["strict"], flush=True)
    out = dict(name=name, roster=roster if name=="pilot" else None,
               lock=None if name=="pilot" else sha256(LOCK.read_bytes()).hexdigest(),
               encoder=encoder, rows=rows, cpu=process_time()-t0)
    save(ROOT/f"{name}.json.gz", out)


if __name__=="__main__":
    for name in sys.argv[1:]:
        lock() if name=="lock" else run(name)
