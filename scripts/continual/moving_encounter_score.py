"""CL538. Reproduce all issued actions from the permitted sample times."""
from pathlib import Path
import json
import numpy as np
from . import moving_encounter as trial,wrist_exchange_score as compare,conditional_drive_score as gap
from .moving_encounter import ROOT,ROLES,job
from .wrist_exchange_score import check,study


def reissue(data,score,role,original):
    if role=='online':
        return compare.reissue(data,score,role)
    bus = trial.transform(role,study.build,None,None)
    actor = trial.Sampled(bus)
    def masked(x,q):
        if actor.tick and not actor.tick%2:
            q = np.full_like(q,np.nan)
        return actor.step(x,q)
    stats = compare.compare.grade(data,score,original,masked,study.snapshot.restore().stride)
    stats.update(stop=actor.stop,uses=bus.__self__.player.flight.uses)
    return stats


def report():
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(m.__file__) for m in (trial,compare,compare.compare,check,check.audit,gap,job))
    rows = []
    cpu = 0.
    for i in (0,1,4,5):
        row = {}
        for role in ('online',*ROLES):
            path = (job.ROOT if role=='online' else ROOT)/f'{role}-{i}.json.gz'
            files.add(path)
            data,score = check.audit.load(path)
            if role=='online':
                original = data
            else:
                cpu += data['cpu']
            assert role==data['role'] and all(original[k]==data[k] for k in
                   ('release','case','condition','rig','profile_sha256'))
            stats = reissue(data,score,role,original)
            stats.update(**compare.contrast(data,original),gap=gap.before_gap(data['record'],score[0]))
            row[role] = stats
            print(i,role,stats['flights'],stats['action'],stats['gap'],stats['stop'],len(stats.get('uses',[])))
        rows.append(row)
    deltas = {k:[r['moving']['flights']-r[k]['flights'] for r in rows] for k in ('online','still')}
    passed = all(sum(d)-max(d)>0 and min(sum(d[:2]),sum(d[2:]))>=0 for d in deltas.values())
    out = dict(rows=rows,deltas=deltas,passed=passed,cpu=cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(passed,cpu)
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
