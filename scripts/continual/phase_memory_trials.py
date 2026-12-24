"""CL944. Reuse CL943's native comparisons on the disjoint CL909 panel."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import timing_transfer as experiment

ROOT = Path('artifacts/cl944_phase_memory')
BODIES = ((1., 0), (.75, 1), (1., 3), (.9, 2))


def run(slot):
    load = experiment.load
    cases = experiment.states.cases

    def first_half(path, files):
        # Present only the first panel with CL943's local game indexing.
        data = load(path, files)
        files.add(Path(__file__))
        if path.parent == experiment.states.ROOT:
            return dict(data, rows=[dict(r, game=r['game']+24) for r in data['rows'] if r['game'] < 24])
        return data

    def first_cases(i, files):
        for args in cases(i, files):
            if args[0]['index'][0] < 24:
                yield args

    with patch.multiple(experiment, ROOT=ROOT, BODIES=BODIES, load=first_half), \
            patch.object(experiment.states, 'cases', first_cases):
        experiment.run(slot)


if __name__ == '__main__':
    run(int(sys.argv[1]))
