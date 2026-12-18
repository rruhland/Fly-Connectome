"""CL462. Check native trials against the same inputs until a changed write."""
import json
from pathlib import Path
from . import local_inverse as study,six_seconds_score as old
from .local_inverse import ROOT
from .transfer_audit import load,inputs


def main():
    stride = study.test.snapshot.restore().stride
    rows = []
    cpu = 0.
    files = [Path(__file__),Path(old.__file__),Path(old.audit.__file__)]
    for slot in range(2):
        path = old.ROOT/f'frozen-{slot}.json.gz'
        files.append(path)
        control,_ = load(path)
        row = {}
        for role in study.ROLES:
            path = ROOT/f'{role}-{slot}.json.gz'
            files.append(path)
            d,score = load(path)
            assert d['role']==role and all(d[k]==control[k] for k in ('case','condition','rig','release'))
            cpu += d['cpu']
            tick = inputs(control,d)
            u,v = (r['record']['tape']['actions'] for r in (d,control))
            record = old.inspect(d,score,stride)
            record['changed'] = tick if tick<min(len(u),len(v)) else None
            row[role] = record
            print(slot,role,record)
        rows.append(row)
    base = old.ROOT/'results.json'
    files.append(base)
    target = [max(row[k]['flights'] for k in ('online','frozen','cold','hold'))
              for row in json.loads(base.read_text())['rows']]
    passed = [k for k in study.ROLES if rows[0][k]['flights']>=target[0] and rows[1][k]['flights']>target[1]]
    pins = {str(f.resolve().relative_to(Path.cwd())):study.test.snapshot.digest(f) for f in files}
    result = dict(rows=rows,pins=pins,cpu=cpu,passed=passed)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(passed,cpu)


if __name__=='__main__':
    main()
