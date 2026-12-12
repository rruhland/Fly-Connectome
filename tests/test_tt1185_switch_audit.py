from scripts.experimental import tt1185_switch_audit as m
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_restart_and_missing_lines():
    def pt(xs):
        deliveries = [dict(leg=i, far_contact=dict(time=i+1),
            near_bounce=dict(ball=[0, -.55, .78]),near_landed=False,
            receive_line=None if x is None else dict(xyz=[x, -1.1, 1.],velocity=[x*5,-3.,0.]))
            for i,x in enumerate(xs)]
        return dict(placements=dict(requested=[],delivered=deliveries))
    a = list(m.offers(pt([.2,-.2,.2])))
    b = list(m.offers(pt([-.25,None,.25,-.25])))
    assert [r['n'] for r in a+b]==[None,2,2,None,None,None,2]
    s = m.summarize(a+b)
    assert s['cross']==[0,3] and s['repeated']==[0,1]
    assert s['unknown']==[0,2] and s['opening']==[0,2]


def test_achieved_transition_counts():
    s = _read(m.ROOT/'summary.json')
    assert _hash(m.PLAN) == s['protocol']
    for label,c in s['cohorts'].items():
        f = m.ROOT/f'{label}.json.gz'
        assert _hash(f) == c['rows']
        for i in range(2):
            assert c['ongoing'][i] == sum(c[k][i] for k in ('unknown','unchanged','single','multiple'))
            assert c['opening'][i] + c['ongoing'][i] == c['all'][i]
