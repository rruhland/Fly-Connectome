"""Recount native awards, verify input alignment and intervention prefixes."""
from pathlib import Path
from hashlib import sha256
import gzip
import json
import numpy as np
from . import async_views_trials as cameras,contact_support_trials as support
from . import contact_transfer as carry,one_contact_trials as lesson
from .ball_effect_score import measure
from . import amount,bounce_table as cross

seen = {}


def load(path):
    with gzip.open(path) as f:
        row = json.load(f)
    for name,h in row['pins'].items():
        if name not in seen:
            seen[name] = sha256(Path(name).read_bytes()).hexdigest()
        assert seen[name]==h,name
    r = row['record']
    assert not r['stats']['invalid']
    n,rise,_ = measure(r)
    q = np.array([v[1] for v in r['history']])
    peak = np.abs(np.rad2deg(q[3:]-q[:-3])*20).max()
    return row,(n,round(peak.item(),1),r['stats']['censored'])


def inputs(a,b):
    assert a['profile_sha256']==b['profile_sha256'] and a['twist']==b['twist']
    r,s = a['record'],b['record']
    u,v = r['tape']['actions'],s['tape']['actions']
    first = next((j for j,(x,y) in enumerate(zip(u,v)) if x!=y),min(len(u),len(v)))
    n = min(len(u),len(v),first+1)
    assert [v[:2] for v in r['history'][:n]]==[v[:2] for v in s['history'][:n]]
    return first


def cameras_audit():
    for root,n,roles in ((cameras.ROOT,2,cameras.vision.ROLES),(support.ROOT,4,support.ROLES)):
        cpu = 0.
        for i in range(n):
            prior = None
            for role in roles:
                d,outcome = load(root/f'{role}-{i}.json.gz')
                cpu += d['cpu']
                r = d['record']
                assert r['stats']['first_read'] is None or r['stats']['first_read']>=5
                mode = d['role']
                for key,parity in (('left',0),('wrist',int(mode!='sync'))):
                    ticks = [t for t,k in r['captures'] if k==key]
                    expected = list(range(parity,len(r['history']),2))
                    assert ticks==([] if key=='wrist' and mode=='outside' else expected)
                if root==support.ROOT:
                    assert d['correction']==role
                    if prior is None:
                        prior,_ = load(cameras.ROOT/f'{mode}-{i%2}.json.gz')
                    inputs(d,prior)
                print(i,role,outcome,r["views"].count("both"),drift(r))
        print(root,round(cpu,2))


def effect_audit():
    cpu = 0.
    for i in range(7):
        source = lesson.different.ROOT if i>=3 else lesson.prior.ROOT
        j = i-3 if i>=3 else i
        control,orig = load(source/f'original-{j}.json.gz')
        _,survey = load(source/f'survey-{j}.json.gz')
        values = []
        for role in ('apply','reverse'):
            d,v = load(lesson.ROOT/f'{role}-{i}.json.gz')
            cpu += d['cpu']
            first = inputs(d,control)
            assert first>=d['signal']['when']
            values.append((v,first))
            if role=="apply":
                observed = [x[:2] for x,*_ in d["record"]["history"][:d["signal"]["when"]+1] if x is not None]
                print("visible drift mm",round(float(np.linalg.norm(np.subtract(observed[-1],observed[0]))*1000),1))
        print(i,orig[0],survey[0],values)
    print(lesson.ROOT,round(cpu,2))


def transfer_audit():
    cpu = 0.
    for i in range(4):
        data = [load(carry.ROOT/f'{k}-{i}.json.gz') for k in carry.ROLES]
        source = data[0][0]
        assert all(d['condition']==source['condition'] and d['release']==source['release'] for d,_ in data)
        print(i,[v for d,v in data],[inputs(source,d) for d,_ in data[1:]])
        cpu += sum(d['cpu'] for d,v in data)
    print(carry.ROOT,round(cpu,2))


def drift(record):
    events = record['tape']['events']
    start = events[0]['ball'][:2]
    distances = [np.linalg.norm(np.subtract(e['ball'][:2],start)) for e in events if e['kind']=='contact']
    return round(float(max(distances,default=0)*1000),1)


def amount_audit():
    cpu = 0.
    for i in range(4):
        path = amount.ROOT/f'donor-{i}.json.gz'
        donor,_ = load(path)
        theta = cross.estimate(path,set())
        data = [load(amount.ROOT/f'{k}-{i}.json.gz') for k in ('carry','sign','reset')]
        source = data[0][0]
        for d,_ in data:
            assert d['signal']==donor['signal'] and d['twist']==donor['twist']
            assert d['condition']==source['condition'] and d['release']==source['release']
        print(i,round(theta,3),[v for d,v in data],[inputs(source,d) for d,_ in data[1:]])
        cpu += donor['cpu']+sum(d['cpu'] for d,v in data)
    print(amount.ROOT,round(cpu,2))


def game_audit():
    job = cross.table
    cpu = branches = 0
    for i in range(3):
        data = job.load(cross.ROOT/f'trial-{i}.json.gz',set())
        rows = data['rows']
        angle = cross.estimate(amount.ROOT/f'donor-{i+1}.json.gz',set()) if i else carry.donor(0,set())
        assert len(rows)==24 and all(r['groups'][0]['measured']==angle for r in rows)
        cpu += data['cpu']
        branches += sum(r['branches'] for r in rows)
        outcomes = [r['groups'][0]['results'] for r in rows]
        for r,g in zip(rows,outcomes,strict=True):
            assert g['frozen']==r['original']
        for k in cross.ROLES:
            won = np.array([bool(g[k]['side']) for g in outcomes])
            stable = sum(g[k]['stable'] for g in outcomes)
            assert stable<=won.sum()
            def vs(base):
                prev = np.array([bool(g[base]['side']) for g in outcomes])
                return (int(sum(won&~prev)),int(sum(prev&~won)))
            print(i,k,won.sum(),stable,vs('frozen'),vs('sign'))
    print(cross.ROOT,round(cpu,2),branches)


def issued_audit():
    from . import issued_action as interface
    period = interface.pulses.PERIOD
    stride = cameras.snapshot.restore().stride
    cpu = 0.
    for i in range(4):
        mode = ('aligned','outside')[i//2]
        control,original = load(cameras.ROOT/f'{mode}-{i%2}.json.gz')
        for role in interface.ROLES:
            d,score = load(interface.ROOT/f'{role}-{i}.json.gz')
            assert d['feedback']==role and d['role']==mode and d['survey']==control['survey']
            first = inputs(control,d)
            r = d['record']
            u = np.asarray(r['tape']['actions'])[:,:5]*stride
            assert not u[1::2].any()
            assert abs(u).max()/period<=interface.STEPS+1.e-8
            sent = (np.asarray(r['history'][0][1])+np.cumsum(u,axis=0))/period
            np.testing.assert_allclose(sent,np.rint(sent),atol=1.e-8,rtol=0)
            print(i,role,original,score,first,round(float(abs(u).max()/period),2))
            cpu += d['cpu']
    print(interface.ROOT,round(cpu,2))


if __name__=='__main__':
    cameras_audit()
    effect_audit()
    transfer_audit()
    amount_audit()
    game_audit()
    issued_audit()
