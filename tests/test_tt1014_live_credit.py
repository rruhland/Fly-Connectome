from copy import deepcopy

from scripts.experimental import tt1014_live_credit as audit


def test_matching_requires_same_prefix_and_executed_alternative():
    note = dict(action=1, feature=[0.5], coeff=[0.15])
    point = dict(card=dict(id=2), shot=dict(name='same'),
                 windows=[dict(t=0, ticks=list(range(11)))],
                 actions=[0]*10+[1],
                 credit=[dict(eligibility=dict(reflex=note), legal=True)])
    other = deepcopy(point)
    game = dict(points=[other])
    alt = other['credit'][0]['eligibility']['reflex']
    assert audit.counterpart(game, point, 0, 0, note) is None
    other['actions'][-1] = alt['action'] = 0
    other['credit'][0]['legal'] = False
    assert audit.counterpart(game, point, 0, 0, note) == 0
    other['actions'][7] = 1
    assert audit.counterpart(game, point, 0, 0, note) is None
    other['actions'][7] = 0
    alt['coeff'] = [0.1]
    assert audit.counterpart(game, point, 0, 0, note) is None


def test_complete_live_audit():
    summary = audit._read(audit.ROOT / 'summary.json')
    assert summary['protocol'] == audit._hash(audit.PLAN)
    for role,h in summary['summaries'].items():
        assert h == audit._hash(audit.SRC/f'{role}.json')
    assert all(r['reached'] for rows in summary['left'].values() for r in rows)
    assert sum(map(len,summary['left'].values())) == 34
    assert len(summary['trials']) == 135
    assert summary['stats']['frozen'] == dict(changes=6, matched=3, gained=0, lost=1)
