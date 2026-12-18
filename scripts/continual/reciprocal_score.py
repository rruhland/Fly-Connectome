"""Verify CL442–446 first-drop comparisons and recalculate qualified flight counts."""
import json
import numpy as np
from .ball_effect_score import load,measure
from . import direct_drop as base,reciprocal_trials as fresh,repeat_gain_trials as learning
from . import mount_view_trials as survey,view_transfer as transfer


def row(d):
    r = d['record']
    count,_,_ = measure(r)
    q = np.array([v[1] for v in r['history']])
    peak = np.abs(np.rad2deg(q[3:]-q[:-3])*20).max()
    heights = {e['index']:e['rise'] for e in r['tape']['events'] if e['kind']=='bounce'}
    drift = [np.linalg.norm(np.subtract(e['impact'],e['center'])[:2])
             for e in r['tape']['events'] if e['kind']=='contact' and e['index']<=count]
    assert not r['stats']['invalid']
    return [count,round(heights.get(4,0)*100,1),round(float(peak),1),
            round(float(1000*max(drift,default=0.)),1),r['stats']['censored']]


def compare(group):
    first,*rest = group
    for d in rest:
        assert d['profile_sha256']==first['profile_sha256'] and d['case']==first['case']
        assert d['record']['history'][0][:2]==first['record']['history'][0][:2]
    return [row(d) for d in group]


def score():
    for root,n,roles in ((fresh.ROOT,2,fresh.ROLES),
             (learning.ROOT,6,('adapt','double','reverse')),
             (survey.ROOT,3,('survey','original','hold')),
             (transfer.ROOT,4,('survey','original','hold'))):
        cpu = 0.
        for i in range(n):
            names = ('adapt','double','unchanged') if i>=2 and root==learning.ROOT else roles
            group = [load(root/f'{role}-{i}.json.gz') for role in names]
            assert all(d['role']==k for d,k in zip(group,names))
            cpu += sum(d['cpu'] for d in group)
            if root==fresh.ROOT:
                group += [load(base.ROOT/f'{k}-{i}.json.gz') for k in ('hold','assisted','online')]
            if root==learning.ROOT:
                if i<2:
                    group.append(load(fresh.ROOT/f'online-{i}.json.gz'))
                first = group[0]['writes'][0][0]
                assert first>0
                for d in group[1:]:
                    assert d['record']['tape']['actions'][:first]==group[0]['record']['tape']['actions'][:first]
            if root in (survey.ROOT,transfer.ROOT):
                assert len({d['twist'] for d in group})==1
                assert not group[-1]['record']['stats']['moved']
                if root==transfer.ROOT:
                    assert all(d['survey']==group[0]['survey'] and d['rig']==group[0]['rig'] for d in group)
            print(i,compare(group))
        if root==survey.ROOT:
            cpu += json.loads((root/'survey.json').read_text())['cpu']
        print(root,round(cpu,2))


if __name__=='__main__':
    score()
