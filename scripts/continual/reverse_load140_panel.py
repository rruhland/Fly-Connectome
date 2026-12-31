"""CL2140. Run unchanged public feedback under three response interpretations."""
from __future__ import annotations

from hashlib import sha256
import gzip
import json
from time import process_time
from unittest.mock import patch

import numpy as np

from . import clock_power132_score as audit
from . import reverse_load140_field as stress
from .reverse_load140_field import plan
from .clock_power132_score import panel, verify


def trial(player, settings, x, camera, cfg, j, past):
    row, lesson = panel.one(x, camera, j, cfg, player, settings)
    attempt = verify.reader.parse(row["record"])
    checked = verify.recover(x, cfg, j, row, attempt)
    tag = player.filter.mode
    # CL2132's independent readout has only the largest reset profile named.
    # Give that audit the same simulated limit on all variants.
    old = verify.source.recipe

    def same_rate(role, models, original):
        w, mode, _ = old(role, models, original)
        return w, mode, player.profile

    with patch.object(verify.source, "recipe", same_rate):
        after, count = verify.reissue(tag, past, lesson, row, attempt)
    assert after == player.save()[1]
    return dict(**row, **checked, reads=count, updated=past != after,
                before=past, after=after, cue=lesson["cue"])


def group(height, i, name, rate, data, prior):
    weights, orig, params, _ = panel.materials()
    x, camera, configs = data
    profiles = {k: panel.source.Skill(k, weights, orig) for k in ("carry", "reset")}
    records = []
    states = {k: [0.]*9+[0] for k in profiles}
    for j, point in enumerate(x):
        pair = []
        for tag, player in profiles.items():
            player.profile = (rate, rate//2)
            row = trial(player, params, point, camera(j), configs[j], j, states[tag])
            states[tag] = row["after"]
            old = plan.original(prior[j], rate)
            assert row["start"] == old["start"]
            if name == "base" and (tag == "carry" or j == 0):
                # Include the entire optical and receipt history, path hash,
                # status clock, contacts and both windows after stopping.
                assert old == json.loads(json.dumps({k: row[k] for k in old}))
            row.update(height=height, i=i, j=j, law=name, rate=rate, mode=tag)
            pair.append(row)
        diff = audit.align(*pair)
        if j == 0:
            assert diff is None and pair[0]["dense_hash"] == pair[1]["dense_hash"]
        assert pair[0]["cue"] == pair[1]["cue"]
        for r in pair:
            r["effect"] = diff
            del r["steps"], r["record"], r["cue"]
        records.extend(pair)
    return records


def encode(rows):
    return json.dumps(rows, sort_keys=True, allow_nan=False, separators=(",", ":"),
                      default=lambda v: v.item()).encode()


def run(height, i):
    if height not in plan.HEIGHTS or i not in range(8):
        raise ValueError("bad group")
    prior = plan.history(height, i)
    data = panel.room(height, i)
    for cfg in data[2]:
        np.testing.assert_array_equal(cfg["law"], stress.base.bodies()["coupled"])
    tests = []
    for name in stress.SIGNS:
        lib = stress.simulator(name)
        with patch.object(stress.field, "library", lambda: lib):
            for rate in plan.CARRY:
                tests.extend(group(height, i, name, rate, data, prior))
    payload = encode(tests)
    path = plan.ROOT / f"{height}-{i}.json.gz"
    if path.exists():
        assert gzip.decompress(path.read_bytes()) == payload
    else:
        with path.open("xb") as f:
            f.write(gzip.compress(payload, compresslevel=6, mtime=0))
    def powers(k):
        return [sum(r["power"] >= k for r in tests if
                    (r["law"], r["rate"], r["mode"]) == (s, rate, "carry"))
                for s in stress.SIGNS for rate in plan.CARRY]
    print(height, i, powers(2), powers(3), flush=True)
    return dict(name=path.name, content=sha256(payload).hexdigest(), offers=len(tests),
                reads=sum(r["reads"] for r in tests), checks=len(tests)//2)


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    start = process_time()
    evidence = stress.observed()
    runs = []
    roster = [("higher", 0)] + [(h, i) for h in plan.HEIGHTS for i in range(8)
                                 if (h, i) != ("higher", 0)]
    for height, i in roster:
        runs.append(run(height, i))
        print(round(process_time()-start, 2), flush=True)
    plan.save(plan.ROOT/"runs.json", dict(evidence=evidence, runs=runs, cpu=process_time()-start))


if __name__ == "__main__":
    main()
