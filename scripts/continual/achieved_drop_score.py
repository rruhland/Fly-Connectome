"""CL414. Reissue every wrist command and test table experience on first drops."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import achieved_drop as trial,probe_drop_score as audit
from .achieved_drop import ROOT,ROLES,job,table,optical,response,digest,_write


def summarize(rows):
    def stats(k):
        x = [r[k] for r in rows]
        return dict(flights=sum(v['flights'] for v in x),full=sum(v['ticks']==120 and not v['invalid'] for v in x),
            invalid=sum(bool(v['invalid']) for v in x),drift=float(np.median([v['first'] for v in x])),
            rise_error=float(np.median([abs(v['rise'][0]-.14) if v['flights'] else .20 for v in x])),
            clearance=min(v['nearest'][2] for v in x),
            settings=[sum(v['flights'] for i,v in enumerate(x) if (i//2)%2==j) for j in (0,1)])
    results = {k:stats(k) for k in ROLES}
    def gains(k,base):
        v,b = results[k],results[base]
        return not v['invalid'] and all(a>c for a,c in zip(v['settings'],b['settings']))
    return dict(stats=results,transfer={k:gains(k,'cold') for k in ('online','initial','frozen')},
                continuing=gains('online','frozen'))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(trial.__file__),Path(audit.__file__)}
    arm = body.Arm()
    models = trial.models(arm,files)
    rows,timing = [],[]
    with np.load(optical.DATA) as z:
        factor,n = response.learn(z)
    cpu = 0.
    for slot in range(4):
        d = table.load(ROOT/f'case-{slot}.json.gz',files)
        cpu += d['cpu']
        assert (slot,factor,n,trial.PROFILES[slot%2])==(d['slot'],d['factor'],d['n'],d['settings'])
        for j,group in enumerate(d['rows']):
            values = {}
            for role in ROLES:
                players = []
                def build(*args):
                    players.append(trial.Player(*args))
                    return players[-1]
                with patch.object(job,'Player',build):
                    v,t = audit.reissue(arm,group[role],factor,models[role],np.eye(5))
                assert v['seed']==31941400+2*slot+j
                assert group[role]['history'][0][:2]==group['cold']['history'][0][:2]
                v['first_change'] = {k:next((i for i,(a,b) in enumerate(zip(group[role]['history'],group[k]['history']))
                    if a[2]!=b[2]),None) for k in ('cold','frozen')}
                m = players[0].model
                v['writes'] = 0 if m is None else m.n-models[role][1].n
                assert (v['writes']>0)==(role in ('online','cold'))
                values[role] = v
                timing.extend(t)
            rows.append(values)
    assert len(rows)==8
    t = np.asarray(timing)/1.e6
    return dict(rows=rows,**summarize(rows),cpu=cpu,timing=dict(n=len(t),p99=np.percentile(t,99,axis=0).tolist(),
         late=(t>1000/60).sum(0).tolist()),pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['stats'],d['transfer'],d['continuing'],d['cpu'],d['timing'])
    for r in d['rows']:
        print(r['online']['seed'],[(k,r[k]['flights'],round(r[k]['first'],4),r[k]['first_change']) for k in ROLES])
