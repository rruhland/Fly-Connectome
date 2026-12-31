"""CL2039. Responsive two-camera comparison. Only the evaluator selects an arm."""
import argparse
from contextlib import nullcontext
import gzip
import json
from time import process_time
from unittest.mock import patch

import numpy as np

from . import response_rate39 as motor, response_rate39_screen as screen
from .response_rate39_bank import original, dev, delivery, live, ROOT, profile, launches, nominal

SEED = 391100
N = 24
T = 8
# (acquired readout, ordinary feedback, sign of earlier timing input)
ROLES = {"stock": ("stock", True, 0), "original": ("original", True, 0),
         "unconditional": ("unconditional", True, 0), "unconditional_frozen": ("unconditional", False, 0),
         "conditional": ("conditional", True, 1), "conditional_frozen": ("conditional", False, 0),
         "zero": ("conditional", True, 0), "reversed": ("conditional", True, -1),
         "timing_only": ("conditional", False, 1)}


class Session(live.Perturbed):
    """Change only the acquired bias. Receipt, saturation and expiry remain authoritative."""
    def attach(self, params, signal):
        self.params = np.asarray(params)
        if (self.params.shape != (motor.DIM,) or not np.isfinite(self.params).all()
                or not np.isfinite(signal) or abs(signal) > 1.):
            raise ValueError("Invalid readout")
        self.signal = np.array([signal])

    def infer(self, ref, rate, q, dq, cue):
        old = self.weights
        self.weights = motor.modify(self.params, self.signal, old, ref[None], rate[None],
                                    q[None], dq[None], np.array([cue.height]), np.array([cue.speed]))[0]
        try:
            return super().infer(ref, rate, q, dq, cue)
        finally:
            self.weights = old


def episode(p, law, i, j, weights, state, params, signal, mode):
    steering, cues = live.coefficients("side")
    agent = Session(weights, steering, state, cues=cues, empty=None)
    agent.attach(params, signal)
    agent.noise = 0.
    agent.vision = live.replay.Optics("paired")
    view = live.Camera(dev.lenses(i, j), agent)
    backend = (nullcontext() if law is None else
               patch.object(live.s, "c", delivery.Apparatus(law)))
    with backend:
        row, log, dense = live.s.run(p, agent, view, details=True)
    if mode in ("original", "stock"):
        static = np.load(dev.STATIC, allow_pickle=False)["params"] if mode == "original" else None
        original.unmodified(log, weights, state, static)
    live.replay.verify(row)
    trace = live.guard.Trace()
    for event in log:
        trace.observe(*event)
    row["reading"] = live.records.bank.pack(trace.reading())
    row["inferred"] = original.timing.first_observation(log, nominal())
    row["late"] = bool(row["active"] and row["hits"] and row["start"]/30 >= row["hits"][0][3])
    row["reason"] = next((q.reason for _, q, _ in log if q.ended),
                         "timeout" if row["active"] else "waiting")
    row.pop("decision_ms")
    dev.audit(p, law, row, dense)
    return row


def run(body):
    start = process_time()
    params = screen.models()
    histories = {k: [] for k in ROLES}
    count = 0
    for i in range(N):
        seed = SEED+i
        p = launches(seed, T, body)
        law = profile(seed, body)
        actors = {k: live.prior.player("curve") for k in ROLES}
        history = dict.fromkeys(ROLES)
        for j in range(T):
            cache = {}
            for k, (model, active, sign) in ROLES.items():
                actor = actors[k]
                state, weights = actor.estimate().values(), actor.weights()
                signal = sign*(history[k] or 0.)
                token = model, signal, state.tobytes(), weights.tobytes()
                if token not in cache:
                    cache[token] = episode(p[j], law, i, j, weights, state, params[model], signal, model)
                    count += 1
                r = dict(cache[token], i=i, j=j, before=actor.save(), applied=signal, memory=history[k])
                if active:
                    actors[k] = live.prior.advance(actor, {"reading": r["reading"]})
                if sign and history[k] is None:
                    history[k] = r["inferred"]
                r["after"] = actors[k].save()
                histories[k].append(r)
            assert len({item["start"] for item in cache.values()}) == 1
            if j == 0:
                for k, (model, _, _) in ROLES.items():
                    for key in ("command", "observed_pitch", "hits", "clearance", "reading", "inferred"):
                        assert histories[k][-1][key] == histories[model][-1][key]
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
    assert json.loads((ROOT / "screen.json").read_bytes())["paired"]
    for name in ("test", "desk"):
        if args.body and args.body != name:
            continue
        start = process_time()
        with patch.object(dev, "STUDY", SEED):
            values = run(name)
        encoded = json.dumps(values, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
        path = ROOT / (name+".json.gz")
        if args.record and not path.exists():
            with path.open("xb") as stream:
                stream.write(gzip.compress(encoded, mtime=0))
        assert gzip.decompress(path.read_bytes()) == encoded
        print("Verified", name, "CPU s", round(process_time()-start, 3), flush=True)


if __name__ == "__main__":
    main()
