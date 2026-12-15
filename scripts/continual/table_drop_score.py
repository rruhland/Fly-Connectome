"""CL086. Reconstruct tool memory and count only independently replayed flights."""
from pathlib import Path
import sys
import numpy as np
from . import table_drop as job,table_impulse_score as sensor
from .table_drop import ROOT,ROLES,old,j,_read,_write,digest


def summary(rows):
    stats = {}
    for role in ROLES:
        n = [r[role]['flights'] for r in rows]
        stats[role] = dict(flights=n,median=float(np.median(n)),tens=sum(v>=10 for v in n),
                           active=sum(r[role]['end'] is None for r in rows))
    primary = stats['carry']
    beat = {k:primary['tens']>=s['tens']+2 and primary['median']>=s['median']
            for k,s in stats.items() if k!='carry'}
    return dict(stats=stats,better=beat,transfer=primary['tens']>=3 and beat['zero'])


def report(reissue=False):
    if reissue:
        sys.setrecursionlimit(5000)
        from scripts.experimental import tt2380_wrist_timing as study
    check = sensor.report()
    assert check==_read(sensor.ROOT/'results.json') and check['criteria']['four']
    files = {Path(__file__),Path(sensor.__file__),sensor.ROOT/'results.json'}
    rows,cpu = [],0.
    for slot,profile in enumerate(job.PROFILES):
        meta = ROOT/f'run-{slot}.json'
        files.add(meta)
        info = _read(meta)
        assert all(digest(k)==h for k,h in info['pins'].items())
        cpu += info['cpu']
        moves = job.prior(slot,files)
        assert moves['carry']==check['groups']['stay']['four']['values'][slot]
        moves['exact'] = old.ANGLES[slot]
        row = dict(slot=slot,profile=profile)
        first = None
        for role in ROLES:
            d = _read(ROOT/f'{slot}-{role}.json.gz')
            t = d['trial']
            assert d['method']==role and d['act']==0 and d['amount']==moves[role]
            assert d['role']==('frozen' if role=='frozen' else 'carry')
            assert t['view']=='wrist' and t['seed']==job.SEED+slot
            assert all(v==t['physics'][k] for k,v in profile.items())
            assert all(v==profile.get(k,1.) for k,v in t['physics'].items())
            assert t['ticks']==len(d['history'])==len(t['actions'])<=job.CAP
            assert t['ticks']==job.CAP or t['reason']
            assert np.max(np.abs(t['actions']))<=.35 and not np.any(np.array(t['actions'])[:,5])
            if first is None:
                first = d['history'][0]
            assert first==d['history'][0]
            if reissue:
                with old.controller(d['amount']):
                    j.reissue(study,d)
            if role=='frozen':
                assert d['final']==dict(e=.8,g=9.81,bias=[0.,0.],trials=0,drift=0.,slide=d['final']['slide'])
            verified = [k for k,_ in d['proof']['verified']]
            row[role] = dict(flights=j.s.base.consecutive(verified),total=t['score'],ticks=t['ticks'],
                         end=t['reason'],amount=d['amount'],rise_mm=j.s.feedback.first_flight(d),
                         clearance_mm=1000*d['proof']['blade_gripper_m'],final=d['final'])
        rows.append(row)
    return dict(**summary(rows),rows=rows,cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report(True)
    _write(ROOT/'results.json',r)
    print(r['stats'],r['better'],r['transfer'],r['cpu'])
