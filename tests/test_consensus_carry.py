import numpy as np
from scripts.continual import consensus_carry as study,consensus_carry_score as graded


def test_before_first_offer_and_after_last():
    cuts,notes,games = study.histories(set())
    assert len(cuts)==len(games)+1==25
    assert len(notes)==81 and sum(r['seen'] for r in notes)==games[-1]['history']
    assert all(np.all(v==0) for v in cuts[0].values())
    seen = [r for r in notes if r['seen']]
    for r,t in zip(seen,seen[1:]):
        np.testing.assert_array_equal(r['after'],t['prior'])
    for j,cut in enumerate(cuts[1:]):
        k = games[j]['history']-1
        np.testing.assert_array_equal(cut['carry'],seen[k]['after'])
        np.testing.assert_array_equal(cut['omit_last'],seen[k]['prior'])
        np.testing.assert_array_equal(cut['first'],seen[0]['after'])
        np.testing.assert_array_equal(cut['reverse'],-cut['carry'])


def test_counterfactual_accounting():
    d = study._read(study.ROOT/'results.json.gz')
    assert all(study.digest(k)==v for k,v in d['pins'].items())
    assert all(d[k]==v for k,v in graded.assess(d['panels']).items())
    assert d['absent']==[12015]
    for panel in d['panels']:
        for v in panel.values():
            assert v['legal']==sum(v['groups'])
            for key in ('zero','omit_last'):
                assert v['legal']==panel[key]['legal']+len(v[key]['saved'])-len(v[key]['lost'])
            assert v['stable']<=v['legal']<=v['hit']
