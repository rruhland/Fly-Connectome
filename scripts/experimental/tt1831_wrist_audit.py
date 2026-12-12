"""Reissue all direct commands from packets and count unbroken flights."""
from pathlib import Path
import numpy as np
from . import tt1830_wrist_drift as W
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1831_wrist_audit')


def sample(src,p,seed,key,view,arm,cls):
    f = src.ROOT/f'{seed}-{view}-{arm}.json.gz'
    z = _read(f)
    assert z['protocol']==_hash(src.PLAN) and z['profile']==key and z['arm']==arm
    t,proof,h = z['trial'],z['proof'],z['history']
    assert t['view']==view and t['seed']==seed and t['physics']==p['physics'][key]
    assert len(h)==t['ticks']==len(t['actions'])<=p['cap']
    assert t['reason'] or t['ticks']==p['cap']
    assert proof['gap']>0 and proof['trace']==t['motor']['goals_and_force_sha256']
    state = _read(W.A.END)['end']
    state['bounce']['e'] = p['priors']['span']
    assert state==z['state'] and state['bounce']['trials']==0
    m = cls(np.array(z['limits']),W.P.S.W.CENTER,p['target'])
    m.lower,m.e = -.38,state['bounce']['e']
    for packet,u in zip(h,t['actions'],strict=True):
        assert m.step(*(None if a is None else np.array(a) for a in packet)).tolist()==u
    assert m.state()==state['bounce']
    scores = [e for e in t['events'] if e['kind']=='bounce']
    assert len(scores)==t['score']==len(proof['verified'])
    assert [s['index'] for s in scores]==[i for i,step in proof['verified']]
    count = next((i for i,v in enumerate(scores) if v['index']!=i+1),len(scores))
    first = next((i for i,(x,q,r) in enumerate(h) if x is not None),len(h))
    return z,dict(source=_hash(f),reason=t['reason'],count=count,score=t['score'],
        censored=t['reason'] is None,first_packet=first,missing_after=sum(x is None for x,q,r in h[first:]),
        ticks=t['ticks'],updates=getattr(m,'updates',[]),rise_mm=[1000*s['rise'] for s in scores[:count]])


def compare(a,b):
    t,u = a['trial'],b['trial']
    assert a['state']==b['state'] and t['events'][0]==u['events'][0]
    j = next((i for i,(x,y) in enumerate(zip(t['actions'],u['actions'])) if x!=y),None)
    n = min(t['ticks'],u['ticks']) if j is None else j+1
    assert a['history'][:n]==b['history'][:n]
    apex = next((e for e in t['events'] if e['kind']=='bounce' and e['index']==1),None)
    if apex:
        assert apex in u['events'] and (j is None or j>=apex['step'])
    return j


def audit():
    p = W.check()
    rows = []
    for seed,key in W.JOBS:
        for view in (['wrist','hybrid'] if key in 'EF' else ['wrist']):
            a,frozen = sample(W,p,seed,key,view,'span_free',W.P.T.Measured)
            b,online = sample(W,p,seed,key,view,'drift',W.L.Drift)
            diff = compare(a,b)
            if diff is not None:
                assert online['updates'][0]['tick']<diff
            rows.append(dict(seed=seed,key=key,view=view,diff=diff,frozen=frozen,online=online))
            print(key,view,frozen['count'],online['count'],diff,online['missing_after'])
    wrist = [r for r in rows if r['view']=='wrist']
    ten = {k:sum(r[k]['count']>=10 for r in wrist) for k in ['online','frozen']}
    ok = ten['online']>=3 and all(r['online']['count']>=10 or (
        r['key'] not in 'EF' and r['frozen']['count']<10) for r in wrist)
    return dict(audit=_hash(Path(__file__)),protocol=_hash(W.PLAN),rows=rows,ten=ten,
                passed=ok,improved=ok and ten['online']>ten['frozen'])


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json',audit())
