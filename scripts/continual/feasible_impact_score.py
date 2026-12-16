"""CL336. Rebuild teacher decisions and pair each intervention with the archive."""
from pathlib import Path
import numpy as np
from . import feasible_impact as job
from .feasible_impact import ROOT,warning,motor,optics,digest,_read,_write


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),warning.ROOT/'results.json'}
    arm,actor = body.Arm(),motor.Motor(False)
    with np.load(optics.gap.DATA) as z:
        shift = z['shift']
    cpu = 0.
    stored = {}
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        for row in d['rows']:
            k = row['launch'],row['leg'],row['tick']
            assert k not in stored
            stored[k] = row
    rows = []
    warnings = _read(warning.ROOT/'results.json')['rows']
    for record,(group,leg,p,r) in zip(warnings,warning.histories(files),strict=True):
        goals = job.alternatives(arm,actor,shift,r,p)
        assert bool(goals)==any(record['decisions'][lead]['forecasts']['online']['radius']>warning.RADIUS
                                for lead in ('cue','8'))
        assert not goals or not record['hit']
        for tick,goal in goals.items():
            row = stored.pop((p['card']['id'],leg,tick))
            assert row['goal']==goal and row['request']==r and row['group']==group
            case = dict(id=row['launch'],leg=leg,tick=tick,group=group,early=tick==0,warning=tick==max(goals),
                        radial=goal['radial'],axial=goal['axial'])
            for role,t in zip(('prior','adjusted'),row['trials'],strict=True):
                _,x,q,ref = p['obs'][r['tick']+tick]
                assert t['h']==dict(x=x,q=q,ref=ref) and t['role']==role
                np.testing.assert_array_equal(job.sequence(actor,ref,goal,tick,role),t['u'])
                legal = next((e for e in t['events'] if e['kind']=='legal_return' and e['side']==1),None)
                hit = any(e['kind']=='contact' and e['side']==1 for e in t['events'])
                side = (1 if legal['location'][0]>=0 else -1) if legal else 0
                assert t['side']==side and t['hit']==hit
                case[role] = dict(hit=hit,legal=bool(side),target=side==r['sign'])
            rows.append(case)
    assert not stored
    summary = {}
    for moment in ('early','warning'):
        entries = [r for r in rows if r[moment]]
        assert len(entries)==7
        for role in ('prior','adjusted'):
            won = [r for r in entries if r[role]['legal']]
            summary[moment+'_'+role] = dict(hit=sum(r[role]['hit'] for r in entries),
                saved=[r['id'] for r in won],target=sum(r[role]['target'] for r in won),
                passed=len({r['group'] for r in won})==2)
    return dict(cpu=cpu,rows=rows,summary=summary,passed=any(g['passed'] for g in summary.values()),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['summary'])
