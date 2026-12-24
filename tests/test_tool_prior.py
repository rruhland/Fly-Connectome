import json
import numpy as np
from scripts.continual import tool_prior as study,table_tool_score as fit


def test_starts_and_matched_filters():
    result=json.loads((study.ROOT/'results.json').read_text())
    prior=np.mean(json.loads((fit.ROOT/'prior.json').read_text()),axis=0)
    for i in range(4):
        rows=study.panel.motor.play.read(study.ROOT/f'part-{i}.json.gz')
        for r,(key,role) in zip(rows,study.panel.plans(i,study),strict=True):
            assert r['role']==role and all(r[k]==v for k,v in key.items())
            if role=='drift':
                continue
            coefs=np.asarray([t['coef'] for t in r['trace']])
            np.testing.assert_allclose(coefs[0],0 if role=='fresh' else prior,atol=1e-12)
            if role=='mean':
                np.testing.assert_allclose(coefs,np.broadcast_to(prior,coefs.shape),atol=1.e-12)
            else:
                assert np.any(np.abs(coefs-coefs[0])>1.e-6)
    assert all(s['n']==24 for s in result['scores'].values())
