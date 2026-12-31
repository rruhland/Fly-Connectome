"""CL2076. Independent nominal evaluation from the archived public optical packets."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from .rival_balance76_live import current, motor, past, ROOT, pins, verify
from .rival_arc72_trial import archive, replay, match, high


def approach(court, case, bank, fitted):
    (_, _, state), p, t, meta, _ = case
    a = replay.prepare(bank, court.limits, p, t, meta)
    n = match.check_start(p, meta, t)
    packets = [v[1] for v in p["obs"][t:t+46]]
    stock = motor.arc.prior.Drive(deepcopy(a), "stock")
    actions = dict(stock=replay.Replay(stock, packets))
    for role in motor.ROLES:
        b = motor.arc.Drive(a, fitted, role)
        tape = np.array([b.issue(packets[k] if k < len(packets) else None) for k in range(46)])
        actions[role] = match.env.fixed(tape)
    replayed = court.run(state, actions, heights=(0.,))
    recorded = p["placements"]["delivered"][meta["j"]]
    expected = replayed["stock"]
    k = min(n, len(expected["q"]))
    np.testing.assert_allclose(expected["tape"][:k], np.array(p["actions"][t:t+k])[:, :5],
                               atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(expected["q"][:k], [v[2] for v in p["obs"][t:t+k]],
                               atol=1.e-7, rtol=0.)
    assert expected["grades"][0]["win"] == recorded["near_landed"]
    assert expected["grades"][0]["hit"] == bool(recorded["near_contact"])
    return dict(index=[meta["i"], meta["p"], meta["j"]], n=n, results=replayed,
                flight=past.fingerprint(p, recorded))


def run():
    dest = ROOT/"recorded.json.gz"
    assert not dest.exists()
    files = {Path(__file__), *verify(), Path(verify.__code__.co_filename),
             Path(pins.__code__.co_filename), current.PLAN}
    files.update(Path(m.__file__) for m in (current, past, replay, archive, match,
                                           match.witness, high, high.motion, high.prior))
    bank, fitted = high.load(files), motor.load(files)
    rows = []
    with match.native(files) as court:
        for case in archive.cases(match, current.ROOT, "carry", files):
            if (case[3]["trial"] or {}).get("branch") not in motor.arc.prior.HIGH:
                continue
            rows.append(approach(court, case, bank, fitted))
    data = dict(rows=rows, pins=pins(files), cpu=process_time())
    with dest.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(data, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    for role in ("stock", *motor.ROLES):
        print(role, sum(r["results"][role]["grades"][0]["win"] for r in rows), len(rows))
    print(data["cpu"])


if __name__ == "__main__":
    sys.setrecursionlimit(8200)
    run()
