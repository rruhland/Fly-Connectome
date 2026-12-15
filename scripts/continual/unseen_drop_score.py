"""CL072. Reconstruct wrist actions and all public commands and score verified flights."""
from pathlib import Path
import sys
import numpy as np
from . import unseen_drop as job
from .unseen_drop import ROOT,ROLES,j,_read,_write,digest


def summary(rows):
    def stats(role):
        scores = [r[role]['flights'] for r in rows]
        return dict(flights=scores,tens=sum(k>=10 for k in scores),thirties=sum(k>=30 for k in scores),
                    active=sum(r[role]['end'] is None for r in rows))
    stats = {k:stats(k) for k in ROLES}
    new,locked,nearest,cold,exact = [stats[k] for k in ROLES]
    def better(b):
        return new['tens']>=b['tens']+2 and new['thirties']>=b['thirties']
    return dict(stats=stats,transfer=new['tens']>=max(3,cold['tens']+2,exact['tens']-1),
                scaling=better(nearest),adaptation=new['thirties']>=locked['thirties']+2
                and new['tens']>=locked['tens'])


def report(reissue=False):
    if reissue:
        sys.setrecursionlimit(5000)
        from scripts.experimental import tt2380_wrist_timing as study
    model = job.fit.fit(*j.rel.p.practice())
    rows,files,cpu = [],[Path(__file__)],0.
    for slot,profile in enumerate(job.PROFILES):
        files.append(ROOT/f'run-{slot}.json')
        info = _read(files[-1])
        assert all(digest(k)==h for k,h in info['pins'].items())
        cpu += info['cpu']
        angle = job.ANGLES[slot]
        with np.load(ROOT/f'first-{slot}.npz') as f:
            moves = job.corrections(model,f['rgb'])
        moves['exact'] = angle
        row = dict(slot=slot,twist=angle)
        first = None
        for role in ROLES:
            d = _read(ROOT/f'{slot}-{role}.json.gz')
            t = d['trial']
            assert d['method']==role and d['act']==0
            assert d['role']==('frozen' if role=='frozen' else 'carry')
            assert d['amount']==moves[role] and abs(d['amount'])<=.18
            assert t['view']=='wrist' and t['seed']==31572000+slot
            assert all(z==profile.get(k,0 if k=='delay_steps' else 1.) for k,z in t['physics'].items())
            assert t['ticks']==len(d['history'])==len(t['actions'])<=job.CAP
            assert t['ticks']==job.CAP or t['reason']
            assert np.max(np.abs(t['actions']))<=.35 and not np.any(np.array(t['actions'])[:,5])
            if first is None:
                first = d['history'][0]
            assert first==d['history'][0]
            if reissue:
                with job.controller(d['amount']):
                    j.reissue(study,d)
            if role=='frozen':
                assert d['final']==dict(e=.8,g=9.81,bias=[0.,0.],trials=0,drift=0.,slide=d['final']['slide'])
            rise = j.s.feedback.first_flight(d)
            flights = j.s.base.consecutive([k for k,_ in d['proof']['verified']])
            row[role] = dict(flights=flights,total=t['score'],ticks=t['ticks'],end=t['reason'],rise_mm=rise,
                             error_mm=abs(rise-120) if rise is not None else None,amount=d['amount'],
                             residual_deg=float(np.rad2deg(angle-d['amount'])),
                             clearance_mm=1000*d['proof']['blade_gripper_m'],final=d['final'])
        rows.append(row)
    return dict(**summary(rows),rows=rows,cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report(True)
    _write(ROOT/'results.json',r)
    print(r['stats'],r['transfer'],r['scaling'],r['adaptation'],r['cpu'])
    for row in r['rows']:
        print(row['slot'],[(role,round(row[role]['residual_deg'],2),row[role]['flights'],row[role]['end']) for role in ROLES])
