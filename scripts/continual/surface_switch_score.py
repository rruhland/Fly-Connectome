"""CL264. Compare the cost of switching and the value of stored estimates."""
from pathlib import Path
import numpy as np
from . import surface_switch_trials as job
from .surface_switch_trials import ROOT,ROLES,_read,_write,digest


def summary(rows):
    y = np.array([r['award'] for r in rows])
    h = np.array([r['hit'] for r in rows])
    a = y[:,0,0]
    out = {}
    for i,k in enumerate(ROLES):
        b = y[:,i,0]
        out[k] = dict(legal=int(b.sum()),stable=int(y[:,i].all(1).sum()),touch=int(h[:,i].sum()),
                      rescued=int((a&~b).sum()),lost=int((~a&b).sum()))
    return out


def report():
    from scripts.experimental import tt1065_rotary_transfer as bodymap
    files = {Path(__file__),Path(job.__file__),bodymap.MODEL}
    cpu = 0.
    panels = []
    blocks = [[],[],[]]
    switches = []
    for i in range(2):
        for prefix in ('live','panel'):
            f = ROOT/f'{prefix}-{i}.json'
            files.add(f)
            d = _read(f)
            assert all(digest(p)==h for p,h in d['pins'].items())
            cpu += d['cpu']
            if prefix=='live':
                records = d['rows']
        assert tuple(d['roles'])==ROLES
        rows = d['rows']
        for r,mode,(record,_,ids) in zip(rows,job.live.schedule(i),
                job.decisions(bodymap.Arm(),job.motor.Motor(False),records),strict=True):
            assert mode==r['mode'] and r['launch']==record['launch']
            assert (record['won'],record['hit'])==(r['award'][0][0],r['hit'][0])
            np.testing.assert_array_equal(ids,r['choice'])
        n = 5-i
        for j,group in enumerate((rows[:n],rows[n:n+5],rows[n+5:])):
            blocks[j].extend(group)
            if j:
                switches.append(group[0])
        s = summary(rows)
        panels.append(dict(scores=s,advance=s['carry']['legal']>max(s[k]['legal'] for k in ('original','shared')),
             before_correct=sum((z['prob']>.5)==(r['mode']=='muted') for z,r in zip(records,rows,strict=True)),
             after_correct=sum((z['after']>.5)==(r['mode']=='muted') for z,r in zip(records,rows,strict=True))))
    all_rows = sum(blocks,[])
    assert len(all_rows)==len(set(r['launch'] for r in all_rows))==28
    initial,regular,again = map(summary,blocks)
    passed = (all(p['advance'] for p in panels) and regular['carry']['legal']>regular['shared']['legal']
              and regular['carry']['legal']>=regular['original']['legal'])
    return dict(panels=panels,initial=initial,regular=regular,again=again,total=summary(all_rows),
                switches=summary(switches),advance=passed,stored=again['carry']['legal']>again['forget']['legal'],
                cpu=cpu,branches=sum(r['branches'] for r in all_rows),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['branches'],d['advance'],d['stored'])
    for k,v in d['total'].items():
        print(k,*(p['scores'][k]['legal'] for p in d['panels']),
              *(d[b][k]['legal'] for b in ('initial','regular','again','switches')),v)
