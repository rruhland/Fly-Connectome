"""Check public input delivery and matched physical evidence. Publish aggregate scores only."""
import argparse
from collections import Counter
import gzip
import json
import numpy as np
from pathlib import Path

from . import first_drop_benchmark as design, drop_views


def assess(record,case,cap):
    s,t = record['stats'],record['tape']
    views = Counter(record['views'])
    received = [i for i,row in enumerate(record['history']) if row[0] is not None]
    lag = case.condition()[1]
    assert all(i>=lag+2 and i%2==lag%2 for i in received)
    assert len(received)==s['reads'] and min(received,default=None)==s['first_read']
    assert len(record['history'])==len(t['actions'])==t['ticks']<=cap
    assert t['ticks']==cap or t['reason']
    assert sum(views.values())==(t['ticks']+1)//2
    assert all(t['physics'][k]==v for k,v in case.condition()[0].items())
    assert s['raw']==design.consecutive(t['events'])
    proof = record['proof']
    assert s['invalid']==bool(proof.get('invalid'))
    if not s['invalid']:
        assert proof['verified']==[[e['index'],e['time']] for e in t['events'] if e['kind']=='bounce']
        assert proof['nearest'][2]>0 and proof['blade_gripper_m']>0
        assert s['credited']==s['raw']
    else:
        assert not s['credited']
    start = next((i for i,u in enumerate(t['actions']) if any(u)),None)
    assert s['first_action']==start
    impact = next((r['time'] for r in t['events'] if r['kind']=='contact'),None)
    active = start is not None and impact is not None and start/design.HZ<impact
    q = np.array([r[1] for r in record['history']])
    speeds = np.rad2deg(abs(q[3:]-q[:-3]))*20
    peak = np.round(speeds.max(axis=0),1).tolist() if len(speeds) else None
    return dict(peak_dps_50ms=peak,flights=s['credited'],at_cap=s['censored'],action_before_contact=active,
                first_action=start,first_read=s['first_read'],views=dict(views),invalid=s['invalid'],
                late_calls=s['late'],ticks=t['ticks'],policy_p99_ms=round(s['policy_p99_ms'],3))


def report(folder):
    rows,views,profiles = {},{},set()
    for file in sorted(folder.glob('*.json.gz')):
        with gzip.open(file) as stream:
            d = json.load(stream)
        case = design.Case(**d['case'])
        profiles.add(d['profile_sha256'])
        if 'rig' in d:
            rig = d['rig']
            by_case = views.setdefault(rig,{})
            assert case.code not in by_case and (case.code,case.release) in [('0000',0),('1111',2)]
            by_case[case.code] = {k:assess(v,case,180) for k,v in d['records'].items()}
        elif file.name.startswith('check-'):
            key = f'{case.code}-{case.release}'
            assert key not in rows and set(d['records'])==set(design.ROLES)
            rows[key] = {k:assess(v,case,design.CAP) for k,v in d['records'].items()}
        else:
            raise ValueError(f'Unexpected evidence in check folder: {file.name}')
    assert len(profiles)==1 and set(rows)=={'0000-0','0000-1','1111-0','1111-1'}
    assert set(views)==set(drop_views.RIGS)
    for name,pair in views.items():
        assert set(pair)=={'0000','1111'}
        for code,entry in pair.items():
            v = entry['table']
            used = set(v['views'])-{'missing'}
            if name in ('outside','wrist'):
                assert used<={name}
            hold = views['left'][code]['hold']
            assert hold['first_action'] is None and not hold['invalid']
            v['hold'] = hold['flights']
            v['pass'] = (v['action_before_contact'] and not v['invalid']
                         and v['flights']>=3 and v['flights']>v['hold'])
    return dict(check=rows,views=views,
                passed=[k for k,p in views.items() if all(v['table']['pass'] for v in p.values())])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    result = report(args.folder)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(result['passed'])
