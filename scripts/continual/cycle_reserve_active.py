"""CL1798 exploratory. Remove only the slope requirement for the longer flights."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import linprog

from . import cycle_reserve as study, cycle_reserve_model as model

ROOT = study.ROOT


class Active(model.Model):
    def phase_bounds(self, j, law):
        a, b = super().phase_bounds(j, law)
        # The last four rows are the two signed slopes and their negatives.
        return a[:-4], b[:-4]

    def candidates(self):
        phases = []
        need = model.demand(self.n, "lively")["need"]
        for j in range(1, len(model.cycle.END)-2):
            a, b = self.phase_bounds(j, "lively")
            sol = linprog(-self.f[j], A_ub=a, b_ub=b, A_eq=self.mean,
                          b_eq=np.zeros(3), bounds=self.box, method="highs")
            assert sol.success
            if -sol.fun >= need:
                phases.append((-sol.fun, j))
        selected = sorted(phases, reverse=True)[:3]
        return [dict(period=self.n, phase=j, peak=peak, **self.integer("lively", j)) for peak, j in selected]


def main():
    lock = ROOT/"limits.json"
    previous = json.loads(lock.read_bytes())
    rows = []
    for panel in (1787, 1765):
        eligible = previous["totals"][str(panel)]["tilt_interior"]["passing"]
        for old, item in study.panel(panel, set()):
            seed = item["seed"]
            if seed not in eligible:
                continue
            p = np.array(old["film"]["params"])
            trials = [t for n in (8, 9) for t in Active(p, n).candidates()]
            assert trials
            quiet = [i for i, t in enumerate(trials) if t.get("witness", {}).get("quiet")]
            print(seed, len(trials), quiet, flush=True)
            rows.append(dict(panel=panel, seed=seed, trials=trials, quiet=quiet))
    files = (lock, ROOT/"ACTIVE.md", Path(__file__).relative_to(Path.cwd()))
    pins = {str(f): sha256(f.read_bytes()).hexdigest() for f in files}
    with (ROOT/"active.json").open("x") as handle:
        json.dump(dict(rows=rows, cpu=process_time(), pins=pins), handle, allow_nan=False,
                  default=lambda v: v.tolist())
        handle.write("\n")


if __name__ == "__main__":
    main()
