"""CL477. Same single-shot estimator on a table failure and a success."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import tool_coordinates as motor
from .tool_coordinates import trial, test

ROOT = Path('artifacts/cl477_failed_transfer')
ROLES = ('fault', 'none', 'success', 'frozen', 'sign', 'posture')
ORIGINAL = trial.donor


class Other(test.Changed):
    def start(self):
        return (-.006, -.003, .255), (.009, -.01, 0.)

    def condition(self):
        return dict(paddle_mass=1.27, mass=.94, strength=.93, gain=.95, delay_steps=2,
                    drag=.9, damping=1.10, friction=.87), 1


def donor(slot, files):
    load = trial.table.load
    def select(path, used):
        row = load(path, used)['rows'][13]
        assert row['id']==5692 and row['hit'] and not row['side']
        return dict(rows=[row])
    with patch.object(trial.table, 'load', select):
        return ORIGINAL(slot, files)


def build(role, measured, success):
    if role == 'none':
        return motor.build('online', None)
    if role == 'success':
        return motor.build('online', success)
    return motor.build('online' if role == 'fault' else role, measured)


def run(slot):
    from . import achieved_drop as base
    files = set()
    first = ORIGINAL(slot, files)
    write = base._write
    worlds = test.trials.worlds

    def setup(stack, base, case, profile, rig):
        return worlds(stack, base, case, profile, 'high')

    def save(path, data):
        for f in files | {Path(trial.__file__), Path(motor.__file__), Path(__file__)}:
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        data.update(rig='high', success=first)
        write(path, data)

    with (patch.multiple(trial, ROOT=ROOT, ROLES=ROLES, Mirror=Other, donor=donor,
                         build=lambda role, v: build(role, v, first)),
          patch.object(test.trials, 'worlds', setup), patch.object(base, '_write', save)):
        trial.run(slot)


if __name__ == '__main__':
    run(int(sys.argv[1]))
