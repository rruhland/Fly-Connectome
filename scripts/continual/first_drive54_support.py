"""CL2054. Compare first decisions under historical simulated public observations only."""
import argparse
from hashlib import sha256
import json
from time import process_time

import numpy as np

from . import sight_play46_report as old, first_drive54_live as drive
from .first_drive54_live import ROOT, live, screen


def extract(row, before, mode):
    """Stop before any changed motion. Later observations supply no outcomes."""
    actor = live.prior.player("curve")
    actor.restore(before)
    history = old.Replay(mode, row["vision"])
    session = drive.agent(actor.weights(), actor.estimate().values(), None, history)
    home = tuple(row["log"][0][7])
    for k, (t, q, blade, frames, on, stop, reason, ref) in enumerate(row["log"]):
        assert tuple(q) == tuple(ref) == home
        packet = tuple(old.CLOCK.Frame(**f) for f in frames)
        obs = old.CLOCK.Observation(t, None, tuple(q), tuple(ref), home, None, blade, packet,
                                    False, False, True)
        proposal, receipt = live.s.issue(session, obs)
        assert (on, stop, reason) == (proposal.enabled, proposal.ended, proposal.reason)
        u = np.rint((np.asarray(receipt.issued)-home)/live.s.session.TICK)
        np.testing.assert_array_equal(u, row["command"][k])
        if on:
            assert row["start"] == k
            return dict(session.first, start=k)
    assert not row["active"]
    return None


def support(points, bank):
    """Raw optical ranges and normalized nearest distance on the six acting measurements."""
    ix = [0, 1, 2, 3, 5, 6]
    x, y = points[:, ix], bank[:, ix]
    scale = np.array([.05, .4, .03, .10, .015, .020])
    out = (x < y.min(0)) | (x > y.max(0))
    nearest = np.linalg.norm((x[:, None]-y[None])/scale, axis=2).min(1)
    return dict(outside=int(out.any(1).sum()), per_input=out.sum(0).astype(int).tolist(),
                nearest=np.quantile(nearest, [.5, .9, 1.]).tolist())


def measure():
    fits = screen.models()
    points = {mode: [] for mode in ("paired", "learned")}
    for i in range(old.N):
        data = old.archive.load(old.ROOT/f"room-{i}.json.gz")
        assert data["i"] == i and data["inputs"] == sha256(old.study.LOCK.read_bytes()).hexdigest()
        for mode, logs in points.items():
            for j, h in enumerate(data["histories"][mode]):
                out = extract(data["rows"][h["row"]], h["before"], mode)
                if out is not None:
                    logs.append(dict(out, i=i, j=j))
    practice = np.load(ROOT/"practice.npy", allow_pickle=False)
    report = {}
    for gate, (mode, rows) in enumerate(points.items()):
        cue, state, base = (np.array([r[key] for r in rows]) for key in ("cue", "state", "base"))
        fit = practice[:, gate]
        training = fit[fit[:, 0] < 60, 1:]
        scores = {}
        for label, coefficients in fits.items():
            first = screen.fit.motor.proposal(coefficients, cue, state, base)
            diff = (first != base).any(1)
            seen = set()
            compatible = 0
            for record, changed in zip(rows, diff, strict=True):
                if record["i"] not in seen:
                    compatible += 1
                    if changed:
                        seen.add(record["i"])
            scores[label] = dict(changed=int(diff.sum()), changed_first=sum(bool(ch) and r["j"] == 0
                                   for ch, r in zip(diff, rows)), sources_changed=len(seen),
                                 compatible=compatible, mean=first.mean(0).tolist())
            for r, u in zip(rows, first, strict=True):
                r[label] = u.tolist()
        report[mode] = dict(n=len(rows), scores=scores, summary=support(cue, training), records=rows)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    start = process_time()
    result = measure()
    payload = json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    path = ROOT/"support.json"
    if args.record and not path.exists():
        with path.open("xb") as f:
            f.write(payload)
    assert payload == path.read_bytes()
    for mode, row in result.items():
        print(mode, row["n"], row["summary"], row["scores"]["learned"])
    print("CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
