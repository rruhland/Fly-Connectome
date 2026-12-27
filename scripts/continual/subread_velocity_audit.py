"""CL1887. Descriptive common-index check from completed probe scores."""
import json
from itertools import product
import numpy as np

from .subread_velocity_replay import ROOT, read, digest
from .subread_velocity_menu import MENU, CUTS

SUMMARY = ROOT / "audit.json"


def aggregate(y):
    """Minimize over monotone paths within each offer before adding over offers."""
    a = np.asarray(y)
    if a.ndim != 3 or a.shape[1] != 3:
        raise ValueError("Expected offer by path by action")
    guaranteed = a.min(axis=1)
    change = guaranteed-guaranteed[:, :1]
    total = guaranteed.sum(axis=0)
    pairs = (guaranteed >= 2).sum(axis=0)
    at = np.argmax(total)
    both = np.flatnonzero((total == total.max()) & (pairs == pairs.max()))
    best = both[0] if len(both) else at
    return dict(unchanged=total[0], unchanged_pairs=pairs[0], common_max=total.max(),
                common_pairs=pairs.max(), simultaneous_maxima=both,
                best_index=best, best_gained=change[:, best].clip(min=0).sum(),
                best_lost=-change[:, best].clip(max=0).sum(),
                best_delta=change[:, best], adaptive_max=guaranteed.max(axis=1).sum(),
                adaptive_pairs=(guaranteed.max(axis=1) >= 2).sum())


def identity(index, donors):
    if index == 0:
        return "unchanged"
    at = 1+3*(len(donors)+1)
    if index < at:
        row, offset = divmod(index-1, 3)
        return dict(seed=donors[row-1] if row else "self", shift=(0, -2, 2)[offset])
    grid = list(product((1, -1), range(6), range(1, 8), range(7)))
    return dict(grid=index-at, request=grid[index-at])


def calculate(raw):
    result = {}
    for k in CUTS:
        rows = [r for r in raw["rows"] if r["cut"] == k]
        ids = [r["seed"] for r in rows]
        size = 1 + (1+len(raw["donors"]))*3 + 588
        selections, common = [], {}
        for r in rows:
            y = np.asarray(r["scores"][0])
            at = np.asarray(r["index"])
            if len(at) == 1:
                at = np.repeat(at, size)
            assert len(at) == size
            selections.append(y[:, at])
            robust = np.sum(y.min(axis=0) >= 2)
            if robust:
                common[str(r["seed"])] = robust
        stats = aggregate(selections)
        winners = {}
        all_scores = np.stack([np.asarray(row["scores"])[:, :, row["index"]]
                               if len(row["index"]) > 1 else np.repeat(
                                   np.asarray(row["scores"]), size, axis=2)
                               for row in rows])
        robust = all_scores[:, 0].min(axis=1).sum(axis=0)
        for index in np.flatnonzero(robust == stats["common_max"]):
            y = all_scores[:, :, :, index]
            change = y-all_scores[:, :, :, 0]
            winners[str(index)] = dict(source=identity(index, raw["donors"]), powers=y.sum(axis=0),
                                       delta={str(seed): d for seed, d in zip(ids, change, strict=True) if d.any()})
        result[str(k)] = dict(seeds=ids, pair_sequences=common, best_assignments=winners, **stats)
    return json.loads(json.dumps(result, default=lambda a: a.tolist()))


def main():
    src = read(MENU)
    result = dict(source=digest(MENU), by_cut=calculate(src))
    if SUMMARY.exists():
        assert json.loads(SUMMARY.read_bytes()) == result
    else:
        with SUMMARY.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    for k, d in result["by_cut"].items():
        print(k, {field: x for field, x in d.items() if field != "seeds"})


if __name__ == "__main__":
    main()
