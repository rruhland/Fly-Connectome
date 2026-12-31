"""CL2054. Paired free-drop simulations. No live path."""
import argparse
from contextlib import nullcontext
import gzip
import json
from time import process_time
from unittest.mock import patch
import numpy as np

from . import first_drive54 as motor, first_drive54_screen as screen
from .first_drive54_cues import GATES, Observer, capture, dev, live, ROOT
from . import response_rate39_live as old

SEED = 541100
N, T = 24, 8
ROLES = {"original": ("original", True), "learned": ("learned", True),
         "constant": ("constant", True), "broken": ("broken", True), "frozen": ("learned", False)}


class Session(old.Session):
    """One direct proposal at the first activation. All receipts follow the ordinary path."""
    def initialize(self, theta, observer):
        self.attach(screen.fit.trial.baseline(), 0.)
        self.theta = theta
        self.vision = observer
        self.noise = 0.
        self.first = None

    def infer(self, ref, rate, q, dq, cue):
        base = super().infer(ref, rate, q, dq, cue)
        if self.first is not None:
            return base
        assert not ref.any() and not rate.any() and not q.any()
        optical = capture(None, self.when, cue, self.screen)[1:]
        proposal = motor.proposal(self.theta, np.asarray([optical]), self.state[None], base[None])[0]
        self.first = dict(cue=optical, state=self.state.tolist(), base=base.tolist(),
                          proposal=proposal.tolist())
        # The ordinary pending proposal remains authoritative for lateral credit on each axis.
        return proposal


def agent(weights, state, theta, observer):
    steering, cues = live.coefficients("side")
    actor = Session(weights, steering, state, cues=cues)
    actor.initialize(theta, observer)
    return actor


def verify(log, weights, state, gate):
    steering, cues = live.coefficients("side")
    prior = old.Session(weights, steering, state, cues=cues)
    prior.attach(screen.fit.trial.baseline(), 0.)
    prior.vision = Observer(gate)
    prior.noise = 0.
    for obs, request, receipt in log:
        replay = prior.predict(obs)
        assert request == replay
        prior.accept(receipt)


def episode(p, law, i, j, weights, state, theta, gate):
    actor = agent(weights, state, theta, Observer(gate))
    view = live.Camera(dev.lenses(i, j), actor)
    backend = (nullcontext() if law is None else patch.object(live.s, "c", old.delivery.Apparatus(law)))
    with backend:
        row, log, dense = live.s.run(p, actor, view, details=True)
    if theta is None:
        verify(log, weights, state, gate)
    live.replay.verify(row)
    trace = live.guard.Trace()
    for event in log:
        trace.observe(*event)
    row["reading"] = live.records.bank.pack(trace.reading())
    row["late"] = bool(row["active"] and row["hits"] and row["start"]/30 >= row["hits"][0][3])
    row["reason"] = next((q.reason for _, q, _ in log if q.ended),
                         "timeout" if row["active"] else "waiting")
    row.pop("decision_ms")
    row["opening"] = actor.first
    assert row["active"] == (actor.first is not None)
    if actor.first is not None:
        assert row["command"][row["start"]][1:4] == actor.first["proposal"]
    dev.audit(p, law, row, dense)
    return row


def run(body):
    start = process_time()
    fits = screen.models()
    impulse = []
    histories = {gate: {k: [] for k in ROLES} for gate in GATES}
    count = 0
    for i in range(N):
        key = SEED+i
        params = old.launches(key, T, body)
        law = old.profile(key, body)
        impulse.append(float(law[2, :, 1].mean()) if law is not None else None)
        for gate in GATES:
            actors = {k: live.prior.player("curve") for k in ROLES}
            for j, p in enumerate(params):
                cache = {}
                for k, (model, active) in ROLES.items():
                    actor = actors[k]
                    state, weights = actor.estimate().values(), actor.weights()
                    token = model, state.tobytes(), weights.tobytes()
                    if token not in cache:
                        cache[token] = episode(p, law, i, j, weights, state, fits[model], gate)
                        count += 1
                    r = dict(cache[token], i=i, j=j, before=actor.save())
                    if active:
                        actors[k] = live.prior.advance(actor, {"reading": r["reading"]})
                    r["after"] = actors[k].save()
                    histories[gate][k].append(r)
                assert len({r["start"] for r in cache.values()}) == 1
                if histories[gate]["original"][-1]["active"]:
                    assert all(r["opening"]["cue"] == histories[gate]["original"][-1]["opening"]["cue"]
                               for r in cache.values())
                if j == 0:
                    assert histories[gate]["learned"][-1]["command"] == histories[gate]["frozen"][-1]["command"]
        if (i+1) % 4 == 0:
            print(body, i+1, count, round(process_time()-start, 3), flush=True)
    for block in histories.values():
        for rows in block.values():
            rows.sort(key=lambda r: (r["j"], r["i"]))
    return dict(body=body, seed=SEED, distinct=count, histories=histories, impulse=impulse)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--record", action="store_true")
    args.add_argument("--body", choices=("test", "desk"))
    opt = args.parse_args()
    dev.locked()
    if not json.loads((ROOT/"screen.json").read_bytes())["paired"]:
        raise ValueError("Screen failed")
    for body in ("test", "desk"):
        if opt.body and opt.body != body:
            continue
        start = process_time()
        with patch.object(dev, "STUDY", SEED):
            data = run(body)
        payload = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
        path = ROOT/(body+".json.gz")
        if opt.record and not path.exists():
            with path.open("xb") as stream:
                stream.write(gzip.compress(payload, mtime=0))
        assert gzip.decompress(path.read_bytes()) == payload
        print("Verified", body, "CPU s", round(process_time()-start, 3), flush=True)


if __name__ == "__main__":
    main()
