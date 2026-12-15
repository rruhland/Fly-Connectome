"""CL070. Reconstruct first decisions and audit independent native flight receipts."""
from pathlib import Path
import sys
import numpy as np
from . import first_roll as j
from .first_roll import _read,_write,digest,ROOT,ROLES


def metrics(rows):
    trial = [r for r in rows if r['twist']]
    sentinel = [r for r in rows if not r['twist']]
    def summary(role):
        scores = np.array([r[role]['flights'] for r in trial])
        return dict(flights=scores.tolist(),median=float(np.median(scores)),
                    tens=int((scores>=10).sum()),survive=sum(not r[role]['end'] for r in trial))
    stats = {role:summary(role) for role in ROLES}
    def benefit(role):
        return stats['carry']['tens']>=stats[role]['tens']+4 and all(
            sum((r['carry']['flights']>=10)-(r[role]['flights']>=10)
                for r in trial if r['twist']==k)>0 for k in (1,2))
    unchanged = all(r['carry']==r['none'] and r['act']==0 for r in sentinel)
    return dict(stats=stats,unchanged=unchanged,
                transfer=stats['carry']['tens']>=6 and unchanged and all(benefit(k) for k in ('none','reverse')),
                adaptation=stats['carry']['tens']>=stats['frozen']['tens']+2 and
                           stats['carry']['median']>=stats['frozen']['median'])


def report(reissue=False):
    if reissue:
        sys.setrecursionlimit(5000)
        from scripts.experimental import tt2380_wrist_timing as study
    choose = j.memory()
    rows,files,cpu = [],[Path(__file__)],0.
    for slot,profile in enumerate(j.PROFILES):
        files.append(ROOT/f'run-{slot}.json')
        meta = _read(files[-1])
        assert all(digest(k)==h for k,h in meta['pins'].items())
        cpu += meta['cpu']
        for twist in ([1,2,0] if slot<2 else [1,2]):
            with np.load(ROOT/f'first-{slot}-{twist}.npz') as f:
                act = choose(f['rgb'])
            row = dict(slot=slot,twist=twist,act=act)
            start = None
            for role in ROLES:
                d = _read(ROOT/f'{slot}-{twist}-{role}.json.gz')
                t,proof = d['trial'],d['proof']
                assert d['act']==act and d['role']==role
                assert t['view']=='wrist' and t['seed']==31570000+slot
                assert all(val==profile.get(k,0 if k=='delay_steps' else 1.) for k,val in t['physics'].items())
                assert t['ticks']==len(d['history'])==len(t['actions'])<=j.CAP
                assert t['ticks']==j.CAP or t['reason']
                assert np.max(np.abs(t['actions']))<=.35 and not np.any(np.array(t['actions'])[:,5])
                if start is None:
                    start = d['history'][0]
                assert start==d['history'][0]
                if reissue:
                    j.reissue(study,d)
                if role=='frozen':
                    assert d['final']==dict(e=.8,g=9.81,bias=[0.,0.],trials=0,drift=0.,slide=d['final']['slide'])
                rise = j.s.feedback.first_flight(d)
                flights = j.s.base.consecutive([k for k,_ in proof['verified']])
                row[role] = dict(flights=flights,total=t['score'],ticks=t['ticks'],end=t['reason'],rise_mm=rise,
                                 clearance_mm=1000*proof['blade_gripper_m'],final=d['final'],
                                 actions=digest_actions(t['actions']))
            rows.append(row)
    return dict(**metrics(rows),rows=rows,cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


def digest_actions(tape):
    from hashlib import sha256
    return sha256(np.asarray(tape,dtype='<f8').tobytes()).hexdigest()


if __name__=='__main__':
    r = report(True)
    _write(ROOT/'results.json',r)
    print(r['stats'],r['transfer'],r['adaptation'],r['cpu'])
    for row in r['rows']:
        print(row['slot'],row['twist'],row['act'],*[row[k]['flights'] for k in ROLES])
