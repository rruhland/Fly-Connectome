"""CL2024. Compare direct opening movements at the same assisted ball history."""
from pathlib import Path
import json
import sys

import numpy as np

from . import rival_open_capture as capture
from .rival_open_capture import ROOT, policy, base


def cases(name, files):
    target = ROOT / f"cuts-{name}.npz"
    record = json.loads(target.with_suffix(".json").read_bytes())
    assert record["pins"] == base.pins(map(Path, record["pins"]))
    files.update([target.with_suffix(".json"), *map(Path, record["pins"])])
    with np.load(target, allow_pickle=False) as z:
        bank = {tuple(row[0]): dict(zip(z.files, row, strict=True))
                for row in zip(*[z[k] for k in z.files], strict=True)}
    stream = capture.openings(record["panels"], files)
    for (idx, p, r, cue, start, guess), old in zip(stream, record["rows"], strict=True):
        assert idx == tuple(old["index"]) and (start, cue) == (old["start"], old["cue"])
        if start is None:
            continue
        yield idx, p, r, cue, start, guess, bank.pop((*idx,start)), bank.pop((*idx,cue))
    assert not bank


def models(files):
    from . import rival_endpoint_native as endpoint, rival_symmetry_match as match
    from . import rival_patch_trial as check
    files.update([Path(__file__), *base.TRAIN, *(Path(m.__file__) for m in (
        capture, policy, base, match, endpoint, check, policy.intercept_memory, policy.posture_reserve))])
    return endpoint.model(files), base.bank()


def prepare(court, sample, models, role):
    idx, p, r, cue, start, guess, early, end = sample
    home = np.asarray(p["obs"][0][3])[:5]
    f = np.asarray(r["choice"]["f"])
    n = cue - start
    if role in ("stock", "late"):
        prefix = np.zeros((n, 5))
    else:
        z = policy.code(*models, home, guess, home, role)
        prefix = policy.commands(z, home, court.limits)[:n]
    state, reason, history = court.advance(early, end, prefix)
    assert not reason, (idx, role, reason)
    if role in ("stock", "late"):
        np.testing.assert_allclose(history, [o[2][:5] for o in p["obs"][start:cue+1]], atol=1e-7, rtol=0.)
    ref = state["ref"][:5]
    z = policy.code(*models, home, f, ref, role) if role != "stock" else None
    return state, prefix, np.asarray(history), z


def stock(sample):
    _, p, r, cue, *_ = sample
    n = min(46, len(p["actions"])-cue, r.get("recovery", r["tick"]+46)-r["tick"])
    if contact := p["placements"]["delivered"][0]["near_contact"]:
        n = min(n, contact["step"]-cue)
    u = np.zeros((46, 5))
    u[:n] = np.array(p["actions"][cue:cue+n])[:, :5]
    return u


def grade(court, sample, models, role, movement=None):
    from . import rival_symmetry_match as match, rival_patch_trial as check
    idx, p, r, cue, *_ = sample
    state, prefix, history, z = prepare(court, sample, models, role)
    if z is None:
        tape = stock(sample)
    else:
        if movement is not None:
            z = movement(np.asarray(r["choice"]["f"]), z)
        tape = policy.commands(z, state["ref"][:5], court.limits)
    out = court.run(state, {"direct": match.env.fixed(tape)})["direct"]
    if role == "stock":
        before = p["placements"]["delivered"][0]
        g = out["grades"][0]
        assert (g["win"], g["hit"]) == (before["near_landed"], bool(before["near_contact"]))
        n = min(len(out["q"]), 46)
        if g["hit"]:
            n = min(n, before["near_contact"]["step"]-cue)
        np.testing.assert_allclose(out["q"][:n], [o[2][:5] for o in p["obs"][cue:cue+n]],
                                   rtol=0., atol=1e-7)
    out.update(pre=prefix.tolist(), poses=history.tolist(), z=None if z is None else z.tolist(),
               guard=check.guard(court, state, out), ref=state["ref"][:5].tolist())
    return out


def run():
    from . import rival_symmetry_match as match
    files = set()
    reader = models(files)
    records = []
    with match.native(files) as court:
        for sample in cases("development", files):
            idx, p, r, cue, start, guess, *_ = sample
            results = {k: grade(court, sample, reader, k) for k in policy.ROLES}
            records.append(dict(index=idx, cue=cue, start=start, guess=guess.tolist(), f=r["choice"]["f"],
                                results=results))
            print(idx, cue-start, {k: ([int(g["win"]) + int(g["hit"]) for g in v["grades"]],
                  int(1000*np.linalg.norm(np.subtract(v["grades"][0]["approach"][1:4],
                                                    v["grades"][0]["approach"][4:7]))))
                  for k, v in results.items()}, round(match.env.cpu(), 1), flush=True)
        match.store(ROOT / "development.json.gz", files, rows=records, checks=court.checks)


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    run()
