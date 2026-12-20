"""CL676. Evaluate camera sensitivity and cross effects of the two table priors."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import background_memory as job,earth_transfer_score as proof
from .background_memory import ROOT,ROLES,worker,digest,trial


def gain(a,b):
    d = np.subtract(a,b)
    h = [int(d[1]+d[2]),int(d[0]+d[3])]
    return dict(delta=d.tolist(),schedules=h,without_best=int(d.sum()-d.max()),
                passed=bool(min(h)>0 and d.sum()>d.max()))


def report():
    write = worker._write
    def finish(path,d):
        begin = process_time()
        files = {Path(__file__),Path(proof.__file__),job.SCREEN,trial.ROOT/'results.json'}
        previous = worker._read(trial.ROOT/'results.json')
        assert all(digest(k)==v for k,v in previous['pins'].items())
        matched = {}
        for role in trial.ROLES:
            for i in range(4):
                paths = [r/f'{role}-{i}.json.gz' for r in (trial.ROOT,ROOT)]
                files.update(paths)
                a,b = map(worker._read,paths)
                assert all(a[k]==b[k] for k in ('profile_sha256','twist','case','release_index','release','condition'))
            matched[role] = np.subtract(d['scores'][role],previous['scores'][role]).tolist()
        scores = d['scores']
        tests = {k:gain(scores[a],scores[b]) for k,a,b in (
            ('joint','online','novice'),('joint_cold_optics','cold','empty'),('clear','erase','online'))}
        print('matched',matched,'tests',tests)
        d.update(matched=matched,tests=tests,acquired=tests['joint']['passed'] and tests['joint_cold_optics']['passed'])
        d['pins'].update({str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
        d['cpu'] += process_time()-begin
        write(path,d)
    with patch.multiple(proof,ROOT=ROOT,ROLES=ROLES,job=job),patch.object(worker,'_write',finish):
        proof.report()


if __name__=='__main__':
    report()
