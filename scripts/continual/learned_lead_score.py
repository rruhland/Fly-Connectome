"""CL530. Recount flights, reissue masked early reads and compare first changed actions."""
from pathlib import Path
import json
from . import learned_lead as trial,wrist_exchange_score as compare,conditional_drive_score as gap
from .learned_lead import ROOT,ROLES,job,study
from .wrist_exchange_score import check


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
            transform = job.prior.transform if role=='online' else trial.transform
            stats = compare.reissue(data,score,role,transform)
            check.audit.inputs(original,data)
            stats.update(**compare.contrast(data,original),gap=gap.before_gap(data['record'],score[0]))
            row[role] = stats
            print(i,role,stats['flights'],stats['action'],stats['gap'],stats['stop'])
        rows.append(row)
    deltas = {k:[r['adaptive']['flights']-r[k]['flights'] for r in rows] for k in ('online','fixed')}
    passed = (all(sum(d)-max(d)>0 and min(sum(d[:2]),sum(d[2:]))>=0 for d in deltas.values())
       and all(r['adaptive']['action'] is not None and r['adaptive']['action']<
               min(r[k]['gap'] for k in ('online','adaptive')) for r in rows[2:]))
    out = dict(rows=rows,deltas=deltas,passed=passed,cpu=cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):study.snapshot.digest(f) for f in files})
    print(passed,cpu)
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
