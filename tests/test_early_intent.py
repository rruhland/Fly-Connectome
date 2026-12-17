import numpy as np
from scripts.continual import early_intent as agent,early_intent_score as score


def test_incoming_window():
    x = [0.,.85,1.,0.,-3.,0.]
    assert agent.features(None,1) is None
    assert agent.features(x,1).shape==(8,)
    assert agent.features(x,-1)[1]==-1
    x[1] = .15
    assert agent.features(x,1) is None
    x[1],x[4] = .4,-.85
    assert agent.features(x,1) is None


def test_forecast_has_no_label_until_write():
    model = agent.Teacher()
    x = agent.features([.15,.56,1.14,-.3,-4.,.5],1)
    y = np.array([.6,-.2,0.,.3,.1])
    before = model.read(x)
    model.observe(x,y)
    assert not before.any()
    pred = model.read(x)
    np.testing.assert_allclose(pred[0],y*(x@x)/(1+x@x))
    np.testing.assert_allclose(pred[1],.5*y)
    np.testing.assert_allclose(pred[2],y)
    assert model.n==1


def test_sufficient_statistics_and_matched_openings():
    d = agent._read(agent.ROOT/'results.json')
    assert all(agent.digest(k)==v for k,v in d['pins'].items())
    assert score.assess(d['stats'],d['pairs'])==d['passed']
    for i,k in enumerate(agent.ROLES):
        history = agent._read(agent.ROOT/k/f'live-{i}.json.gz')['games']
        assert len(history)==24
        assert score.lessons(history)==d['updates'][k]
        for g,h in zip(history,agent._read(agent.FROZEN)['games'],strict=True):
            score.verify_opening(g,h)


def test_relocated_evidence():
    """Check each original checksum by reversing just the recorded path moves."""
    import gzip
    import hashlib
    import json
    from pathlib import Path
    old = agent._read(agent.ROOT/'relocation.json')
    paths = set(old)
    def h(b):
        return hashlib.sha256(b).hexdigest()
    def pack(v):
        return json.dumps(v,separators=(',',':'),allow_nan=False).encode()
    for path,meta in old.items():
        row = agent._read(Path(path))
        assert h(pack({k:v for k,v in row.items() if k!='pins'}))==meta['evidence_sha256']
        assert set(row['pins'])=={k.replace('scripts/continual/anticipation','scripts/continual/early_intent')
                                 for k in meta['pins']}
        for k,v in meta['pins'].items():
            if k in paths:
                assert old[k]['sha256']==v
            elif k=='scripts/continual/anticipation_trials.py':
                assert h(Path('scripts/continual/early_intent_trials.py').read_bytes().replace(
                    b'early_intent',b'anticipation'))==v
            else:
                assert row['pins'][k.replace('scripts/continual/anticipation','scripts/continual/early_intent')]==v
        row['pins'] = meta['pins']
        raw = pack(row)+b'\n'
        assert h(gzip.compress(raw,mtime=0) if path.endswith('.gz') else raw)==meta['sha256']
