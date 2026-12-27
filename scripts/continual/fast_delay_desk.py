"""CL1878. Check the local velocity correction on historical public measurements."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import body_surprise as persistent, desk_transfer_score as source, fast_delay as motor

ROOT = Path("artifacts/cl1878_fast_delay")
REPORT = ROOT/"desk.json"
PRIOR = ROOT.parent/"cl1867_body_surprise/results.json.gz"


def turns(y):
    now, before = y[1:, 0], y[:-1, 0]
    return 1+np.flatnonzero((abs(now) >= 2) & (abs(before) >= 2) & (now*before < 0))


def summarize(rows):
    summary = {}
    for key in ("slow", "fast", "copy", "reverse", "speed"):
        errors = [abs(d[key]-d["change"]) for d in rows]
        held = np.concatenate([e[d["held"]] for d, e in zip(rows, errors, strict=True)])
        third = np.array([d[key][2, 0] for d in rows])
        summary[key] = dict(early=np.mean([e[:5] for e in errors]),
                            axis=np.mean([e[:5] for e in errors], axis=(0, 1)),
                            whole=np.mean([e.mean() for e in errors]),
                            third=third, positive=(third >= .5).sum(),
                            third_error=np.mean([e[2, 0] for e in errors]),
                            holds=len(held), held=held.mean() if len(held) else None)
    return summary


def examine():
    tapes, learned, _, pins, clock = source.inputs()
    for f in (PRIOR, ROOT/"PROTOCOL.md", Path(__file__), Path(motor.__file__), Path(persistent.__file__)):
        pins[str(f.resolve().relative_to(Path.cwd()))] = sha256(f.read_bytes()).hexdigest()
    if pins[str(PRIOR)] != "33c2d09a525889d4a5c45fd0986341a0d7df8128b5cfa34a59acbf90efed7b64":
        raise ValueError(PRIOR)
    earlier = json.loads(gzip.decompress(PRIOR.read_bytes()))["desk"]
    model = persistent.Memory(persistent.prior(learned))
    rows, reversals = [], []
    previous = None
    for k, (tape, archive) in enumerate(zip(tapes, earlier, strict=True), 41):
        local = motor.Transient()
        model.begin()
        slow, fast = [], []
        for i, u in enumerate(tape.u):
            base = model.predict(u)[0]
            slow.append(base)
            fast.append(local.predict(base))
            y = tape.q[i+1]-tape.q[i]
            local.observe(y)
            model.observe(y)
        model.finish()
        slow, fast = np.array(slow), np.array(fast)
        np.testing.assert_allclose(slow, np.array(archive["predictions"]["full"])[:, 0],
                                   atol=1.e-10, rtol=0.)
        change = np.diff(tape.q, axis=0)
        copy = np.zeros_like(change)
        if previous is not None:
            copy[:len(previous)] = previous[:len(copy)]
        previous = change
        held = (tape.u == 0).all(1)
        rows.append(dict(id=k, slow=slow, fast=fast, copy=copy, reverse=2*slow-fast,
                         speed=np.vstack([np.zeros(3), change[:-1]]), held=held, change=change))
        if k >= 51:
            for j in turns(change):
                reversals.append(dict(id=k, interval=j, held=held[j], slow=slow[j, 0],
                                      fast=fast[j, 0], observed=change[j, 0]))
    assert len(reversals) == 6
    return dict(pins=pins, clock=clock, rows=rows, reversals=reversals,
                stats=dict(first=summarize(rows[:1]), preceding=summarize(rows[1:10]),
                           later=summarize(rows[10:])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    result = examine()
    raw = json.dumps(result, default=lambda x: x.tolist(), allow_nan=False, indent=2).encode()+b"\n"
    if parser.parse_args().record:
        with REPORT.open("xb") as f:
            f.write(raw)
    elif raw != REPORT.read_bytes():
        raise ValueError(REPORT)
    print(result["stats"]["later"], result["reversals"], "CPU", round(process_time(), 3))
