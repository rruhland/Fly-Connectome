"""Rebuild the public player, recover saturation and compare verified first rises."""
from pathlib import Path
from statistics import mean

import numpy as np

from . import tt1712_downward_response as T
from .tt4_transfer_trial import _hash,_read,_write

ROOT = T.ROOT


def check(file,p,seed,arm):
    z = _read(file)
    assert z['arm']==arm and z['protocol']==_hash(T.PLAN)
    kind,lower = T.ARMS[arm]
    state = _read(T.S.A.END)['end']
    state['bounce']['e'] = p['priors'][kind]
    assert z['state']==state and state['bounce']['trials']==0
    t, proof = z['trial'],z['proof']
    assert t['physics']==p['physics'] and t['seed']==seed and t['view']=='hybrid'
    assert proof['gap']>0. and proof['trace']==t['motor']['goals_and_force_sha256']
    assert len(proof['verified'])==t['score']
    contact = next((v for v in t['events'] if v['kind']=='contact'),None)
    stop = contact['step'] if contact else t['ticks']
    first = next((v for v in t['events'] if v['kind']=='bounce' and v['index']==1),None)
    args = (np.array(z['limits']),T.S.W.CENTER,T.S.W.RISE)
    control = T.Measured(*args)
    control.lower, control.e = lower,state['bounce']['e']
    plain = T.K.Fixed(*args)
    plain.e = control.e
    requests = []
    for i,(packet,u) in enumerate(zip(z['history'],t['actions'],strict=True)):
        values = [None if v is None else np.array(v) for v in packet]
        assert control.step(*values).tolist()==u
        if lower==-.04:
            assert plain.step(*values).tolist()==u
        if i<stop and control.request:
            requests.append(control.request)
    assert control.state()==state['bounce']
    # Retrospective TT1065 encoder estimate, spanning the first contact interval.
    if contact and stop<len(z['history']):
        poses = control.arm.pose(np.array([z['history'][i][1] for i in (stop-1,stop)]))
        vz = float((poses[1,2]-poses[0,2])*60)
    else:
        vz = None
    result = dict(source=_hash(file),rise_mm=first['rise']*1000 if first else None,
        error_mm=abs(first['rise']-p['target'])*1000 if first else None,
        requests=requests,precontact_ticks=stop,encoder_mps=vz,
        clipped=sum(raw<lower for raw,_ in requests))
    return z,result


def analyze():
    p = _read(T.PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    assert T.priors()==p['priors'] and p['arms']=={k:list(v) for k,v in T.ARMS.items()}
    rows = []
    for seed in p['seeds']:
        row = dict(seed=seed)
        for arm in T.ARMS:
            z,r = check(ROOT/f'{seed}-{arm}.json.gz',p,seed,arm)
            if arm=='original':
                ref = z
            assert ref['trial']['events'][0]==z['trial']['events'][0]
            diff = next((j for j,(a,b) in enumerate(zip(ref['trial']['actions'],z['trial']['actions']))
                         if a!=b),None)
            n = min(len(z['history']),len(ref['history'])) if diff is None else diff+1
            assert ref['history'][:n]==z['history'][:n]
            row[arm] = dict(r,first_action_change=diff)
        rows.append(row)
    complete = all(r[a]['error_mm'] is not None for r in rows for a in T.ARMS)
    means = {a:mean(r[a]['error_mm'] for r in rows) for a in T.ARMS} if complete else {}
    wins = {a:sum(r['split_free']['error_mm']<r[a]['error_mm'] for r in rows)
            for a in T.ARMS if a!='split_free'} if complete else {}
    passes = complete and wins['original']>=6 and means['split_free']<=.8*means['original']
    return dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),rows=rows,
                means_mm=means,split_free_wins=wins,passed=passes)


if __name__=='__main__':
    out = analyze()
    _write(ROOT/'summary.json',out)
    print(out['means_mm'],out['split_free_wins'],out['passed'])
