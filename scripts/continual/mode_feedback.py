"""CL659. Collect distinct new motor outcomes for chronological learning."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import effect_modes as model, paired_rosters as panel
from .effect_modes import job,bridge,ROLES

ROOT = Path('artifacts/cl659_mode_feedback')


class Readout(model.Readout):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        files.update((Path(__file__),Path(panel.__file__),model.ROOT/'results.json'))


def run(slot):
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES),patch.object(bridge,'Bank',Readout),patch.object(
            job.cuts,'cases',panel.cases):
        job.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
