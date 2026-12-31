"""CL2030 post-pilot diagnosis. Check fallback concentration on the original draws."""

from collections import Counter
from hashlib import sha256
import json
from time import process_time

import numpy as np

from . import rally_mixture as model, rally_mixture_audit as audit

REPORT = model.ROOT / "fallback.json"


def run():
    bank = model.load()
    summary = json.loads(audit.SUMMARY.read_bytes())
    stream = sha256()
    counts = Counter()
    groups = Counter()
    shots = {False: [], True: []}
    for game in range(audit.N_BLOCK):
        for point in range(audit.N_SHOT):
            r = bank.issue(audit.SEED, game, point)
            stream.update(model.canonical(r) + b"\n")
            steps = r["halvings"]
            counts[steps] += 1
            shots[bool(steps)].append(r["shot"])
            if steps:
                groups[tuple(r["source_ids"])] += 1
    if stream.hexdigest() != summary["replay"]["stream_sha256"]:
        raise ValueError("Pilot stream changed")
    top_group, n = groups.most_common(1)[0]
    rows = {sid: x for sid, x in zip(bank.ids, bank.x, strict=True)}
    x = np.stack([rows[i] for i in top_group])
    low, high = bank.limits
    result = dict(stream_sha256=stream.hexdigest(), halvings=dict(sorted(counts.items())),
                  fallback_groups=len(groups), sampled_rows=len(bank.groups),
                  distinct_neighborhoods=len({tuple(row) for row in bank.groups}),
                  largest_group_count=n, largest_group_ids=top_group,
                  largest_group_min_margin=np.minimum(x[:, :6] - low, high - x[:, :6]).min(0).tolist())
    for flag, subset in shots.items():
        x = model.array(subset)
        result["reduced" if flag else "ordinary"] = dict(
            n=len(x), near_fit=audit.proximity(x, bank.x, bank.x.std(0)),
            geometry=audit.geometry(x, summary["drag_lift"]))
    return result


if __name__ == "__main__":
    start = process_time()
    data = run()
    data["cpu_seconds"] = process_time() - start
    with REPORT.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print(data)
