from pathlib import Path

import numpy as np

from scripts.experimental import tt1860_exchange_effect as E


def test_released_predictions_and_grouping():
    s = E._read(E.ROOT/'summary.json')
    assert all(E._hash(Path(k)) == h for k, h in s['pins'].items())
    rows = E._read(E.ROOT/'rows.json')
    early = [r for r in rows if r['panel'] <= E.SPLIT]
    test = [r for r in rows if r['panel'] > E.SPLIT]
    assert {r['launch'] for r in early}.isdisjoint(r['launch'] for r in test)
    assert len({r['prefix'] for r in rows}) == 214
    assert E.breakdown(early) == s['training']
    assert E.breakdown(test) == s['test']
    assert s['test']['repeated'] == dict(legal=12, arrivals=25, launches=16)
    for name in test[0]['risk']:
        pred = E.predict(early, test, name.split('_'))
        np.testing.assert_allclose(pred, [r['risk'][name] for r in test])
    for name, rows in [('later', [r for r in test if r['leg']>1]),
                       ('repeated', [r for r in test if r['repeat']])]:
        for model, scores in E.score(rows).items():
            for metric, value in scores.items():
                np.testing.assert_allclose(value, s['test_scores'][name][model][metric])


def test_public_inputs_only():
    tick = dict(x=[0.,-.6,1.,0.,-4.,-2.], q=[0.]*5, ref=[.2]*5)
    previous = dict(outgoing=[[15, [.2,-1.,1.,.1,3.,2.]]])
    current = dict(t=90, ticks=[tick], pre=[dict(q=[.1]*5)])
    z = E.public(previous, current)
    assert z['stroke'][-2:] == [75, .2]
    np.testing.assert_allclose(z['recovery'][-7:], [-.1]*5+[.2,.2])
    current['ticks'].append(None)
    assert E.public(previous,current) == z
