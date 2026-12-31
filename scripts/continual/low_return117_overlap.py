"""CL2117. Separate repeated public histories from single exposures in saved results."""
from collections import defaultdict
import json
from pathlib import Path
from time import process_time
import gzip


ROOT = Path("artifacts/cl2117_low_return")


def partition(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["prefix"]].append(row)
    return ([v[0] for v in groups.values() if len(v) == 1],
            [v[0] for v in groups.values() if len(v) > 1],
            [r for v in groups.values() if len(v) > 1 for r in v])


def totals(rows):
    out = dict(n=len(rows))
    for key in ("archive", "low"):
        grades = [r["results"][key]["grades"] for r in rows]
        out[key] = dict(wins=sum(g[0]["win"] for g in grades),
                        stable=sum(all(q["win"] for q in g) for g in grades))
    return out


def counts(development, transfer):
    prior = {r["prefix"] for r in development}
    single, repeated, shared = partition(transfer)
    assert len(single)+len(shared) == len(transfer)
    return dict(development_overlap=totals([r for r in transfer if r["prefix"] in prior]),
                single=totals(single), shared_first=totals(repeated), shared_all=totals(shared))


def main():
    def read(name):
        with gzip.open(ROOT/f"{name}.json.gz", "rt") as f:
            return json.load(f)["rows"]
    result = counts(read("development"), read("transfer"))
    print(result)
    with (ROOT/"overlap.json").open("x") as output:
        json.dump(dict(cpu=process_time(), **result), output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
