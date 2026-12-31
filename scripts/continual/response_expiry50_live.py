"""CL2050. Responsive projected cues with earlier public evidence only."""
import argparse
from contextlib import nullcontext
import gzip
import json
from time import process_time
from unittest.mock import patch

import numpy as np

from . import response_rate39_live as original
from .response_rate39_live import live, dev, profile, launches, delivery
from . import response_smooth43_live as parent, response_smooth43 as motor
from .response_expiry50_screen import ROOT, models, MODES

SEED = 501100
N, T = 24, 8
ROLES = {**{k: (k, True) for k in (*MODES, "stock")},
         **{k+"_frozen": (k, False) for k in ("empirical", "empirical_deferred", "unconditional")}}


class Session(live.Perturbed):
    """A continuous joint feedback with one public optical memory."""
    def attach(self, params, theta, mode):
        self.params = np.array(params, float)
        self.theta = np.array(theta, float)
        self.mode = mode if mode in ("stock", "unconditional") else "full"
        self.defer = mode.endswith("_deferred")
        self.repetition = np.zeros(1)
        self.trace = []
        if (mode not in (*MODES, "stock") or self.params.shape != (motor.original.DIM,)
                or self.theta.shape != (motor.DIM,) or not np.isfinite(self.params).all()
                or not np.isfinite(self.theta).all()):
            raise ValueError("Invalid feedback")

    def infer(self, ref, rate, q, dq, cue):
        old = self.weights
        self.repetition = motor.missing(self.repetition, self.screen.fresh)
        self.trace.append(float(self.repetition[0]))
        trace = np.where(self.repetition == .5, 0., self.repetition) if self.defer else self.repetition
        self.weights = motor.modify(self.theta, trace, self.params, old,
                                    ref[None], rate[None], q[None], dq[None],
                                    np.array([cue.height]), np.array([cue.speed]), self.mode)[0]
        try:
            return super().infer(ref, rate, q, dq, cue)
        finally:
            self.weights = old


def verify(log, mode, weights, state, params, theta):
    """Independent CL1992 and CL2039 proposal replay from identical public observations."""
    if mode == "stock":
        original.original.unmodified(log, weights, state, None)
    if mode in ("unconditional", "independent"):
        steering, cues = live.coefficients("side")
        if mode == "unconditional":
            agent = original.Session(weights, steering, state, cues=cues, empty=None)
            agent.attach(params, 0.)
        else:
            agent = parent.Session(weights, steering, state, cues=cues, empty=None)
            agent.attach(params, theta, "full")
        agent.noise = 0.
        agent.vision = live.replay.Optics("paired")
        for obs, proposal, receipt in log:
            again = agent.predict(obs)
            assert (again.change, again.enabled, again.ended) == (
                proposal.change, proposal.enabled, proposal.ended)
            agent.accept(receipt)


def episode(p, law, i, j, weights, state, params, theta, mode):
    steering, cues = live.coefficients("side")
    agent = Session(weights, steering, state, cues=cues, empty=None)
    agent.attach(params, theta, mode)
    agent.noise = 0.
    agent.vision = live.replay.Optics("paired")
    view = live.Camera(dev.lenses(i, j), agent)
    backend = (nullcontext() if law is None else
               patch.object(live.s, "c", delivery.Apparatus(law)))
    with backend:
        row, log, dense = live.s.run(p, agent, view, details=True)
    verify(log, mode, weights, state, params, theta)
    live.replay.verify(row)
    trace = live.guard.Trace()
    for event in log:
        trace.observe(*event)
    row["reading"] = live.records.bank.pack(trace.reading())
    row["late"] = bool(row["active"] and row["hits"] and row["start"]/30 >= row["hits"][0][3])
    row["reason"] = next((q.reason for _, q, _ in log if q.ended),
                         "timeout" if row["active"] else "waiting")
    row.pop("decision_ms")
    row["repetition"] = agent.trace
    assert len(agent.trace) == max(0, row["end"]-row["start"])
    dev.audit(p, law, row, dense)
    return row


def run(body):
    start = process_time()
    params, fits = models()
    histories = {k: [] for k in ROLES}
    count = 0
    for i in range(N):
        seed = SEED+i
        p = launches(seed, T, body)
        law = profile(seed, body)
        actors = {k: live.prior.player("curve") for k in ROLES}
        for j in range(T):
            cache = {}
            for k, (model, active) in ROLES.items():
                actor = actors[k]
                state, weights = actor.estimate().values(), actor.weights()
                token = model, state.tobytes(), weights.tobytes()
                if token not in cache:
                    theta = fits.get(model.split("_")[0], fits["independent"])
                    cache[token] = episode(p[j], law, i, j, weights, state, params, theta, model)
                    count += 1
                r = dict(cache[token], i=i, j=j, before=actor.save())
                if active:
                    actors[k] = live.prior.advance(actor, {"reading": r["reading"]})
                r["after"] = actors[k].save()
                histories[k].append(r)
            assert len({item["start"] for item in cache.values()}) == 1
            if j == 0:
                for k, (model, _) in ROLES.items():
                    assert histories[k][-1] == dict(histories[model][-1], after=histories[k][-1]["after"])
        if not (i+1) % 4:
            print(body, i+1, count, round(process_time()-start, 3), flush=True)
    for rows in histories.values():
        rows.sort(key=lambda r: (r["j"], r["i"]))
    return dict(body=body, seed=SEED, distinct=count, histories=histories)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--body", choices=("test", "desk"))
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    dev.locked()
    if not json.loads((ROOT/"screen.json").read_bytes())["paired"]:
        raise ValueError("Screen failed")
    for name in ("test", "desk"):
        if args.body and args.body != name:
            continue
        start = process_time()
        with patch.object(dev, "STUDY", SEED):
            values = run(name)
        encoded = json.dumps(values, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
        path = ROOT/(name+".json.gz")
        if args.record and not path.exists():
            with path.open("xb") as stream:
                stream.write(gzip.compress(encoded, mtime=0))
        assert gzip.decompress(path.read_bytes()) == encoded
        print("Verified", name, "CPU s", round(process_time()-start, 3), flush=True)


if __name__ == "__main__":
    main()
