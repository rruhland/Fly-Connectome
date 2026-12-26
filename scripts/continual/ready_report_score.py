"""CL1292. Compare the same offline report on the public export and Ready-format simulations."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median
import subprocess
from time import process_time

from . import ready_report as review, paddle_future_score as source

ROOT = Path('artifacts/cl1292_ready_report')


def simulated(r):
    data = source.convert(r,100.)
    for s,m,d in zip(data['samples'],data['marks'],r['detections'],strict=True):
        assert s['stamp']==d['gate']['stamp']+100 and m[0]==d['face']
        m[1] = d['ball']
        m[2] = d['wrist']['ball'] if d['wrist'] else None
    return data


def summarize(rows):
    flights = [r['flight'] for r in rows if r['flight']]
    early = [r for r in rows if r['frames']]
    checks = [r['motion']['opening'] for r in rows if r['motion'] and r['motion']['opening']]
    return dict(offers=len(rows),early=len(early),visible=sum(bool(r['scaled']) for r in early),
                enlarged=sum(bool(r['enlarged']) for r in early),missing=[sum(bool(r['missing'][j])
                for r in early) for j in range(3)],both=len(flights),
                checked=sum(s['state'] in ('different','within sample') for s in checks),
                different=sum(s['state']=='different' for s in checks),
                **{k:median(r[k] for r in flights) for k in ('drift_r','interval_ms','rise_r')})


def main():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(review.__file__),Path(source.__file__),
             Path(review.optics.__file__),Path(review.future.__file__),Path(review.arm.__file__),
             Path(review.response_check.__file__),Path(review.arm.logs.__file__),
             Path(__file__).with_name('cross_axis.py'),review.response_check.PRIOR,review.arm.PRIOR}
    blobs = {ref:subprocess.check_output(['git','show',ref]) for ref in (review.optics.DESK,review.arm.logs.SOURCE)}
    profile = review.arm.Profile()
    actual = [review.describe(t,s,profile) for t,s in review.paired(*(StringIO(b.decode('utf-8-sig')) for b in blobs.values()))]
    assert len(actual)==8
    report = ROOT/'desk65.html'
    report.write_text(review.html(actual,'Public Desk 65 · recordings 51–58'),encoding='utf-8')
    files.add(report)
    panel = []
    for g in range(4):
        path = ROOT.parent/'cl1272_elbow_play'/f'part-{g}.json.gz'
        files.add(path)
        profile = review.arm.Profile()
        with gzip.open(path) as f:
            for r in json.load(f):
                if r['role']=='online' and r['offer']<8:
                    record = simulated(r)
                    panel.append(review.describe(*review.native(record),profile))
    assert len(panel)==32
    stats = dict(desk=summarize(actual),sim=summarize(panel))
    d = dict(desk=actual,sim=panel,stats=stats,blobs={k:sha256(v).hexdigest() for k,v in blobs.items()},
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
             cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(stats,d['cpu'])


if __name__=='__main__':
    main()
