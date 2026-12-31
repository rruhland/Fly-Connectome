"""Offline CL2074 campaign costs, including how many repeats cover initial population."""
import json
from pathlib import Path

from .rival_speed74_bench import OUT, base


def combine(rows, unit):
    measured = {key: sum(item[unit] for item in parts) for key, parts in rows.items()}
    orig, fill = measured["original"], measured["fill"]
    warm = (measured["warm"]+measured["repeat"])/2
    def ratio(repetitions):
        return repetitions*orig/(fill+(repetitions-1)*warm)
    return dict(sums=measured, original_over_fill=orig/fill, original_over_mean_repeat=orig/warm,
                original_over_branch=measured["branch_original"]/measured["branch"],
                branch_over_repeat=measured["branch_original"]/measured["branch_repeat"],
                warm_worker_estimate={str(n): ratio(n) for n in (1, 2, 3, 5, 10, 20)})


def read():
    path = OUT/"comparison.json"
    sample = json.loads(path.read_bytes())
    trials = sample["trials"]
    return dict(cpu=combine(trials, "cpu"), wall=combine(trials, "wall"),
                comparison_cpu=sample["total"], comparison_wall=sample["wall"],
                setup=sample["setup"], setup_wall=sample["setup_wall"],
                peak_kib=sample["maxrss_kib"], cache=sample["cache"],
                pins={str(p): base.sha(p) for p in (path, OUT/"profile.json",
                                                    OUT/"PROTOCOL.md", Path(__file__).resolve().relative_to(Path.cwd()))})


if __name__ == "__main__":
    report = read()
    with (OUT/"summary.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
