"""CL478. Posterior over observations since an unannounced change."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import failed_transfer as study, contact_coverage as coverage

ROOT = Path('artifacts/cl478_switch_memory')
ROLES = ('all', 'wins', 'last', 'median', 'posture')
STOPS = (7, 15)
SLOTS = [0]*6 + [1]*8 + [2]*4 + [1]*4 + [0]*2


class Segments:
    def __init__(self):
        self.mean = np.array([])
        self.var = np.array([])
        self.weights = np.array([])

    def update(self, value):
        if value is None:
            return float(self.weights @ self.mean)
        if not np.isfinite(value):
            raise ValueError('Non-finite measurement')
        # Branch before receiving this observation, condition both hypotheses.
        mean = np.r_[0., self.mean]
        var = np.r_[64., self.var]
        prior = np.r_[.1, .9*self.weights]
        scale = var + .75**2
        logp = np.log(prior) - .5*(np.log(scale) + (value-mean)**2/scale)
        weight = np.exp(logp-logp.max())
        keep = weight > 0.
        self.weights = weight[keep]/weight.sum()
        self.mean = (mean + var*(value-mean)/scale)[keep]
        self.var = (var*.75**2/scale)[keep]
        return float(self.weights @ self.mean)


def stream(files):
    records = [study.trial.table.load(study.trial.table.ROOT/f'live-{i}.json.gz', files)['rows']
               for i in range(3)]
    all_read, paid = Segments(), Segments()
    seen, out = [], []
    for i, slot in enumerate(SLOTS):
        row = records[slot][i]
        value = coverage.read(slot, row, files, False)
        if value is not None:
            seen.append(value)
        estimate = all_read.update(value)
        wins = paid.update(value if row['side'] else None)
        out.append(dict(launch=row['id'], paid=bool(row['side']), value=value,
                        all=estimate, wins=wins, last=seen[-1] if seen else 0.,
                        median=float(np.median(seen[-5:])) if seen else 0.))
    assert len(set(r['launch'] for r in out)) == len(out)
    return out


def run(slot):
    from . import achieved_drop as base
    assert slot in (1, 2)
    files = set()
    rows = stream(files)
    k = STOPS[slot-1]
    assert SLOTS[k]==slot
    estimates = rows[k]

    def build(role, measured, success):
        if role=='posture':
            return study.motor.build(role, estimates['all'])
        return study.motor.build('online', estimates[role])

    write = base._write
    def save(path, data):
        for f in files | {Path(study.__file__), Path(coverage.__file__), Path(__file__)}:
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        data.update(measured=estimates['all' if data['role']=='posture' else data['role']], index=k)
        write(path, data)
    with (patch.multiple(study, ROOT=ROOT, ROLES=ROLES, build=build),
          patch.object(base, '_write', save)):
        study.run(slot)


if __name__ == '__main__':
    run(int(sys.argv[1]))
