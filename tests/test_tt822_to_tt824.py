from pathlib import Path
import numpy as np
from scripts.experimental import tt824_skill_credit as A
from scripts.experimental.tt4_transfer_trial import _read,_hash

M,W = A.M,A.W


def test_wing_activation_and_replay():
    s = _read(W.ROOT/'summary.json')
    assert s['protocol']==_hash(W.PLAN)
    assert s['paired'] and s['imitate'] and not s['credit']
    assert W.stats(s['rows'])==s['pooled']
    assert s['pooled']['legal']==[12,23,20]
    assert s['pooled']['loss']==[0,1,0]
    for r in s['rows']:
        assert _hash(W.path(r))==r['file']
        z = _read(W.path(r))
        assert z['replay']['commands']==W.digest_json(z['tape'])
        assert W.cue(z['history'][0]['x'])
        assert r['legal'][2]==r['legal'][int(z['need']>=.5)]


def test_left_course_continuity_and_credit():
    p = M.check()
    a = _read(M.ROOT/'summary.json')
    assert a['protocol']==_hash(M.PLAN)
    assert all(a['transfer'].values()) and not a['learned']
    for k,n in zip(M.ROLES,[71,69,71,83],strict=True):
        s = a['results'][k]
        assert s['total']==s['coverage']['answered']==n
        state = M.initial(p,k).state()
        for i,h in enumerate(s['files']):
            f = M.path(k,i)
            assert h==_hash(f)
            z = _read(f)
            assert z['start']==state
            state = z['end']
        assert len(state['lessons'])==(len(p['lessons']) if k!='cold' else 0)+(s['left'] if k in ('carry','cold') else 0)


def test_selected_reward_only_and_earlier_recall():
    s = _read(A.ROOT/'summary.json')
    assert s['protocol']==_hash(A.PLAN)
    assert s['acceleration'] and s['retained'] and not s['benefit']
    for k in A.ROLES:
        assert A.study(k,s['rows'])==s['results'][k]
    m = A.initial('cold')
    key = np.array(s['rows'][0]['key'])
    assert m.lessons==[]
    assert not A.score(m,'cold',key,[False,True],True)['legal']
    assert m.lessons==[[key.tolist(),0,0]]
    assert m.choose(key)['use']
    before = m.state()
    assert A.score(m,'cold',key,[False,True],False)['legal']
    assert m.state()==before
