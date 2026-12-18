"""CL441. Paired CPU costs, alternating call order after warmup."""
import json
from pathlib import Path
import sys
from time import perf_counter_ns,process_time
import numpy as np
from . import camera_replay_score as original,fast_white as fast
from .camera_replay import read

ROOT = Path('artifacts/cl441_fast_rgb')


class Bench:
    def __init__(self):
        self.rows = []

    def pair(self,rig,frames):
        order = (read,fast.read) if len(self.rows)%2==0 else (fast.read,read)
        times = {}
        answers = []
        for fn in order:
            start = perf_counter_ns()
            answers.append(fn(rig,frames))
            times[fn] = (perf_counter_ns()-start)*1.e-6
        self.rows.append([times[read],times[fast.read]])
        (a,m),(b,n) = answers
        assert m==n
        if a is None:
            assert b is None
        else:
            np.testing.assert_array_equal(a,b)
        return a,m


def main(paths):
    from .achieved_drop import digest
    assert len(paths)==2
    start = process_time()
    files = [Path(__file__),ROOT/'PROTOCOL.md',Path(fast.__file__),Path(fast.__file__).with_suffix('.cpp'),
             Path(original.__file__),Path(original.replay.__file__),original.ROOT/'results.json']
    reports = []
    for i,folder in enumerate(paths):
        b = Bench()
        result = original.check(i,folder,b.pair)
        t = np.array(b.rows[1:])
        assert len(t)==result['accepted']==90
        reports.append(dict(hash=result['accepted_sha256'],packets=result['verified'],
            percentiles=np.percentile(t,[50,95,99,100],axis=0).tolist(),
            over_60=(t>1000/60).sum(0).tolist(),over_30=(t>1000/30).sum(0).tolist()))
        print(reports[-1],flush=True)
    out = dict(cases=reports,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main(sys.argv[1:])
