"""Check public camera estimates and the independently verified flight records."""
import json
import sys
from pathlib import Path
import numpy as np
from . import visual_transfer as job
from .visual_transfer import ROOT,PLAN,CAP,PROFILES,ROLES,read,digest,s,v


def report(reissue=False):
    if reissue:
        sys.setrecursionlimit(5000)
        from scripts.experimental import tt2380_wrist_timing as study
    table = v.report()
    pins = {str(p):digest(p) for p in (PLAN,Path(job.__file__),Path(__file__),v.DATA,v.ROOT/'results.json')}
    scores = {role:[] for role in ROLES}
    cpu = 0.
    for slot,physics in enumerate(PROFILES):
        frame = ROOT/f'frame-{slot}.npz'
        pins[str(frame)] = digest(frame)
        with np.load(frame) as f:
            image = f['rgb']
        timing = read(ROOT/f'time-{slot}.json')
        assert timing['script']==digest(job.__file__)
        cpu += timing['cpu']
        for role in ROLES:
            path = ROOT/f'{role}-{slot}.json.gz'
            d = read(path)
            pins[str(path)] = digest(path)
            tape,proof = d['trial'],d['proof']
            assert d['role']==role and d['plan']==digest(PLAN)
            assert tape['view']=='wrist' and tape['seed']==31538001+slot
            assert all(x==physics.get(k,0 if k=='delay_steps' else 1.) for k,x in tape['physics'].items())
            assert tape['ticks']==len(d['history'])==len(tape['actions'])<=CAP
            assert tape['ticks']==CAP or tape['reason']
            assert np.max(np.abs(tape['actions']))<=.35 and not np.any(np.array(tape['actions'])[:,5])
            expected = job.registration(role,slot,table,image)
            np.testing.assert_allclose(d['estimate'],expected,atol=1.e-10)
            assert abs(v.radians_to_deg(expected,v.rotation(slot))-d['error_deg'])<.15
            if reissue:
                job.reissue(study,d)
            rise = s.feedback.first_flight(d)
            scores[role].append(dict(seed=tape['seed'],consecutive=s.base.consecutive([k for k,_ in proof['verified']]),
                total=tape['score'],ticks=tape['ticks'],reason=tape['reason'],rise_mm=rise,
                error_mm=abs(rise-120.) if rise is not None else None,angle_deg=d['error_deg'],
                sightings=sum(row[2] is not None for row in d['history']),clearance_mm=1000*proof['blade_gripper_m']))
    tens = {role:sum(row['consecutive']>=10 for row in block) for role,block in scores.items()}
    passed = tens['carry']>=max(3,tens['nominal']+2,tens['exact']-1)
    return dict(rows=scores,tens=tens,advance=passed,earlier_advantage=passed and tens['carry']>tens['first'],
                cpu=cpu,pins=pins)


if __name__=='__main__':
    out = report(True)
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out['tens'],out['advance'],out['earlier_advantage'],out['cpu'])
    for role,rows in out['rows'].items():
        print(role,[(r['consecutive'],r['reason'],round(r['angle_deg'],3),round(r['error_mm'] or 0.,1),
                      r['sightings'],r['ticks']) for r in rows])
