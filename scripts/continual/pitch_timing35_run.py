"""CL2035. Experimental observer on fresh paired simulations, evaluator only."""
from contextlib import nullcontext
from hashlib import sha256
import argparse
import gzip
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import pitch_field_run as dev, pitch_timing35 as timing
from .pitch_field_run import delivery, live, echo

ROOT = Path("artifacts/cl2035_pitch_timing")
SEED = 203500
ROLES = {k+"_"+m: sign for k in ("static", "stock")
         for m, sign in (("zero", 0), ("learned", 1), ("reversed", -1))}


def agent(weights, state, static, shift):
    params, cues = live.coefficients("side")
    a = (live.Perturbed if static is None else echo.Echo)(
        weights, params, state, cues=cues, empty=None)
    if static is not None:
        a.attach(static, False)
    if shift is not None:
        a.frame = timing.Frame(shift)
    a.noise = 0.
    a.vision = live.replay.Optics("paired")
    return a


def unmodified(log, weights, state, static):
    """Independent original proposals on identical inputs at each zero-control prefix."""
    original = agent(weights, state, static, None)
    for obs, request, receipt in log:
        actual = original.predict(obs)
        assert actual.change == request.change and actual.enabled == request.enabled
        assert actual.ended == request.ended
        original.accept(receipt)


def episode(p, law, i, j, weights, state, static, shift, nominal):
    a = agent(weights, state, static, shift)
    view = live.Camera(dev.lenses(i, j), a)
    backend = (nullcontext() if law is None else
               patch.object(live.s, "c", delivery.Apparatus(law)))
    with backend:
        row, log, dense = live.s.run(p, a, view, details=True)
    if shift == 0.:
        unmodified(log, weights, state, static)
    live.replay.verify(row)
    trace = live.guard.Trace()
    for event in log:
        trace.observe(*event)
    row["reading"] = live.records.bank.pack(trace.reading())
    row["inferred"] = timing.first_observation(log, nominal)
    row["late"] = bool(row["active"] and row["hits"] and row["start"]/30 >= row["hits"][0][3])
    row["reason"] = next((q.reason for _, q, _ in log if q.ended),
                         "timeout" if row["active"] else "waiting")
    row.pop("decision_ms")
    dev.audit(p, law, row, dense)
    return row


def play(body, law, nominal, static):
    settings = [dev.room(i, body) for i in range(dev.GROUPS)]
    games = {k: [] for k in ROLES}
    count = 0
    start = process_time()
    for i, p in enumerate(settings):
        actors = {k: live.prior.player("curve") for k in ROLES}
        shifts = dict.fromkeys(ROLES)
        for j in range(dev.OFFERS):
            cache = {}
            for k, sign in ROLES.items():
                actor = actors[k]
                motor = k.split("_")[0]
                w = actor.weights()
                state = actor.estimate().values()
                shift = 0. if shifts[k] is None else sign*shifts[k]
                token = motor, shift, w.tobytes(), state.tobytes()
                if token not in cache:
                    params = static if motor == "static" else None
                    cache[token] = episode(p[j], law, i, j, w, state, params, shift, nominal)
                    count += 1
                entry = dict(cache[token], i=i, j=j, before=actor.save(), memory=shifts[k],
                             applied=shift)
                if shifts[k] is None:
                    shifts[k] = entry["inferred"]
                actors[k] = live.prior.advance(actor, {"reading": entry["reading"]})
                entry["after"] = actors[k].save()
                games[k].append(entry)
            for motor in dev.MOTORS:
                trio = [games[motor+"_"+x][-1] for x in ("zero", "learned", "reversed")]
                assert len({v["memory"] for v in trio}) == 1
                if trio[0]["memory"] is None:
                    assert trio[0] == trio[1] == trio[2]
            assert len({v["start"] for v in cache.values()}) == 1
        if (i+1) % 4 == 0:
            print(body, i+1, count, round(process_time()-start, 2), flush=True)
    for entries in games.values():
        entries.sort(key=lambda r: (r["j"], r["i"]))
    return dict(body=body, seed=SEED, count=count, histories=games)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--body", choices=dev.BODIES)
    args = parser.parse_args()
    dev.locked()
    assert sha256((ROOT / "PROTOCOL.md").read_bytes()).hexdigest() == (
        "7a8c1017200cf7bb8cca06d77a1ca173d5ac51d2b5d52969c6998dcea523b386")
    static = np.load(dev.STATIC, allow_pickle=False)["params"]
    kernels = delivery.read(delivery.fit.FIT)["kernels"]
    nominal = np.array(kernels["same"][:2])
    for body in dev.BODIES:
        if args.body and args.body != body:
            continue
        start = process_time()
        with patch.object(dev, "STUDY", SEED):
            data = play(body, kernels.get(body), nominal, static)
        encoded = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
        path = ROOT / (body+".json.gz")
        if args.record and not path.exists():
            with path.open("xb") as stream:
                stream.write(gzip.compress(encoded, mtime=0))
        assert gzip.decompress(path.read_bytes()) == encoded
        print("Verified", body, "CPU s", round(process_time()-start, 3), flush=True)


if __name__ == "__main__":
    main()
