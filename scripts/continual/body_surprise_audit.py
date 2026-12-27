"""CL1867. Post hoc attribution and tape-overlap check on saved actions."""
import argparse
import gzip
import json

import numpy as np

from .body_surprise_score import windows
from .body_surprise_trials import ROOT, check


def evaluate(data, earlier):
    past = {np.asarray(r["u"]).tobytes() for r in earlier["panels"]["ordinary"]}
    roles = data["roles"]
    full = roles.index("full")
    audit = {}
    for panel, rows in data["panels"].items():
        distinct = []
        for r in rows:
            u, q = np.array(r["u"]), np.array(r["q"])
            tape = np.vstack([r["prefix"], u[:, 0]])
            if tape.tobytes() not in past:
                distinct.append(r)
            origin = np.sum(r["prefix"], axis=0)
            positions = u.cumsum(0)
            assert abs(positions).max() <= 34 and abs(origin+positions).max() <= 34
            assert abs(u).max() <= 8 and not u[17:].any()
            assert abs(np.diff(u, axis=0, prepend=np.broadcast_to(
                r["prefix"][-1], (1, len(roles), 3)))).max() <= 4
            assert np.all(u[16] == np.sign(u[15])*np.maximum(abs(u[15])-4., 0.))
            x = (u**2).sum(2).cumsum(0) + (np.clip(abs(u)-4., 0., None)**2).sum(2)
            assert np.all(x <= x[:, :1])
            err = abs(q[1:]-np.asarray(r["target"])[1:, None]).mean((0, 2))
            r["error"] = err
        assert len(rows)-len(distinct) == data["overlaps"]
        filtered = {k: dict(n=len(g), error=dict(zip(roles, np.mean([r["error"] for r in g], 0),
                                                      strict=True)))
                    for k, g in windows(distinct).items()}
        diagnostic = {}
        for k, group in windows(rows).items():
            force = np.asarray([r["load"] for r in group])
            predicted = np.array([r["opening"] for r in group])
            err = abs(force[:, None]-predicted).mean((0, 2))
            correct = (force[:, None]*predicted > 0).sum((0, 2))
            acted = np.asarray([r["u"] for r in group])
            change = (acted != acted[:, :, full:full+1]).any(-1)
            diagnostic[k] = dict(n=len(group), initial_error=dict(zip(roles, err, strict=True)),
                                 sign=dict(zip(roles, correct, strict=True)),
                                 by_five=dict(zip(roles, change[:, :5].any(1).sum(0), strict=True)))
        audit[panel] = dict(filtered=filtered, diagnostic=diagnostic)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    data, previous = [json.loads(gzip.decompress((ROOT/p).read_bytes()))
                      for p in ("play.json.gz", "results.json.gz")]
    check("audit.json", evaluate(data, previous), parser.parse_args().record)
