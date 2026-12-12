"""Reconstruct wrist-only decisions and validate onset and physical awards."""
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1970_wrist_chain as T
from .tt4_transfer_trial import _read,_write,_hash

B,F,P = T.B,T.F,T.P


def replay(tape,lens,role):
    nominal = F.audit.survey(tape['survey'])
    model = T.player(nominal,np.asarray(tape['limits']),lens,role)
    assert model.bounce.trials==0 and isinstance(model.bounce.arm,T.Chain)==(role!='external')
    model.begin('bounce')
    lag = B.N.M.lag
    with patch.object(B.N.M,'lag',lambda w,a,r:0. if w is None else lag(w,a,r)):
        for (obs,q,ref,x),u in zip(tape['history'],tape['trial']['actions'],strict=True):
            sight = None if obs is None else SimpleNamespace(center=np.array(obs[:2]),radius=obs[2])
            assert model.command(sight,np.asarray(q),np.asarray(ref),obs).tolist()==u
            assert model.history[-1][-1]==x
    assert model.bounce.state()==tape['state'] and model.bounce.delay==tape['delay']
    return model.bounce.updates


def report():
    lens = F.calibrate()['checkpoint']
    p = _read(T.PLAN)
    rows = []
    for seed,key in T.JOBS:
        data = {}
        for role in T.ROLES:
            path = T.ROOT/f'{key}-{role}.json.gz'
            tape = _read(path)
            assert tape['role']==role and tape['protocol']==_hash(T.PLAN)
            trial,proof = tape['trial'],tape['proof']
            assert trial['physics']==p['physics'][key] and trial['seed']==seed and trial['view']=='wrist'
            assert trial['ticks']==len(tape['history'])<=270 and (trial['reason'] or trial['ticks']==270)
            assert proof['gap']>0 and trial['motor']['goals_and_force_sha256']==proof['trace']
            awards = [e for e in trial['events'] if e['kind']=='bounce']
            assert [e['index'] for e in awards]==[i for i,_ in proof['verified']]
            assert len(awards)==trial['score']
            count = next((i for i,e in enumerate(awards) if e['index']!=i+1),len(awards))
            rises = [e['rise']*1000 for e in awards[:count]]
            updates = replay(tape,lens,role)
            data[role] = dict(sha=_hash(path),delay=tape['delay'],ticks=trial['ticks'],gap=proof['gap'],
                count=count,reason=trial['reason'],rises=rises,updates=len(updates))
            if role=='motor':
                base = tape
            else:
                data[role]['first_difference'] = F.audit.compare(base,tape)
        rows.append(dict(seed=seed,profile=key,**data))
    stats = {}
    for k in T.ROLES:
        runs = [row[k] for row in rows]
        first = [abs(r['rises'][0]-P.S.W.RISE*1000) for r in runs if r['count']]
        stats[k] = dict(ten=sum(r['count']>=10 for r in runs),
            capped=sum(r['reason'] is None for r in runs),
            mae=mean(first) if len(first)==len(rows) else None,
            commands=sum(r['ticks'] for r in runs),minimum_gap=min(r['gap'] for r in runs))
    return dict(protocol=_hash(T.PLAN),checker=_hash(Path(__file__)),rows=rows,stats=stats)


if __name__=='__main__':
    s = report()
    _write(T.ROOT/'summary.json',s)
    print(s['stats'])
