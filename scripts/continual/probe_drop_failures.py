"""CL393. Preserve rejected geometry as an invalid trial instead of losing the entire slot."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import probe_drop as job


def run(slot):
    from scripts.experimental import tt1091_simultaneous_contact as check
    class Recorder(check.Simultaneous):
        def check(self,tape):
            if self.nearest is not None and self.nearest[2]<=0:
                assert self.samples==round(tape['time']/self.court.model.opt.timestep)+1
                return dict(invalid='clearance',nearest=self.nearest,blade_gripper_m=self.blade_gap,
                    samples=self.samples,verified=[])
            return super().check(tape)
    write = job._write
    def save(path,d):
        d['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = job.digest(__file__)
        write(path,d)
    with patch.object(check,'Simultaneous',Recorder),patch.object(job,'_write',save):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
