"""CL1162. Grade paired timing summaries and prediction errors by camera update."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean,median
import subprocess
from time import process_time

from . import camera_margin as run

ROOT = Path('artifacts/cl1162_camera_margin')


def grade(rows,j):
    entries = [r['observations'][j] for r in rows.values() if len(r['observations'])>j
               and 'observed' in r['observations'][j]]
    paired = [r for r in entries if r['forecast']]
    def losses(k):
        return [abs(r['forecast'][k]-r['observed']) for r in paired]
    def errors(k):
        return dict(mae=mean(losses(k)),optimistic=sum(
            r['forecast'][k]>0 and r['observed']<=0 for r in paired))
    scores = {k:errors(k) for k in ('median','first','latest')}
    omit = {k:mean(sorted(a-b for a,b in zip(losses(k),losses('median'),strict=True))[:-1])
            for k in ('first','latest')}
    passed = all(x>0 and scores[k]['optimistic']>=scores['median']['optimistic'] for k,x in omit.items())
    return dict(n=len(entries),positive=sum(r['observed']>0 for r in entries),
                median=median(r['observed'] for r in entries),paired=len(paired),
                scores=scores,omit=omit,passed=passed)


def main():
    start = process_time()
    images = subprocess.check_output(['git','show',run.optical.DESK],text=True)
    motor = run.joints.recorded()
    files = {Path(__file__),ROOT/'PROTOCOL.md',*[Path(m.__file__)
             for m in (run,run.optical,run.optical.spot,run.joints)]}
    result = {}
    for lag in (10,40,70):
        rows = run.review(images,motor,lag)
        grades = [grade(rows,j) for j in range(3)]
        result[lag] = dict(rows=rows,grades=grades)
        print(lag,[(r['positive'],r['median'],r['passed']) for r in grades])
    result.update(pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
                  inputs={run.optical.DESK:sha256(images.encode()).hexdigest(),
                          run.joints.SOURCE:sha256(motor.encode()).hexdigest()},cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
