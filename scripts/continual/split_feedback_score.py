"""Score the CL465 interventions after native replay."""
from pathlib import Path
import json
from . import split_feedback as study,six_seconds_score as check,transfer_audit as audit
from .split_feedback import ROOT,ROLES,test


def main():
    files = [Path(__file__),Path(check.__file__),Path(audit.__file__)]
    cpu = 0.
    rows = []
    stride = test.snapshot.restore().stride
    for slot in range(2):
        controls = []
        for folder,role in ((test.ROOT,'online'),(study.local.ROOT,'diagonal')):
            path = folder/f'{role}-{slot}.json.gz'
            files.append(path)
            controls.append(audit.load(path)[0])
        row = {}
        for role in ROLES:
            path = ROOT/f'{role}-{slot}.json.gz'
            files.append(path)
            d,score = audit.load(path)
            cpu += d['cpu']
            assert d['role']==role
            rec = check.inspect(d,score,stride)
            for control in controls:
                assert all(d[k]==control[k] for k in ('case','condition','rig','release'))
                i = audit.inputs(control,d)
                u,v = [x['record']['tape']['actions'] for x in (d,control)]
                rec['vs_'+control['role']] = i if i<min(len(u),len(v)) else None
            print(slot,role,rec)
            row[role] = rec
        rows.append(row)
    passed = [k for k in ROLES if rows[0][k]['flights']>=8 and rows[1][k]['flights']>=6
              and max(r[k]['peak'] for r in rows)<=55.]
    pins = {str(p.resolve().relative_to(Path.cwd())):test.snapshot.digest(p) for p in files}
    (ROOT/'results.json').write_text(json.dumps(dict(rows=rows,cpu=cpu,passed=passed,pins=pins),indent=2)+'\n')
    print(cpu,passed)


if __name__=='__main__':
    main()
