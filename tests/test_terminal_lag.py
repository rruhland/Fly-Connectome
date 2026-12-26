from copy import deepcopy

import numpy as np

from scripts.continual import terminal_lag_score as score
from scripts.continual.terminal_lag_score import archive,model,ROOT


def test_inverse_hits_the_linear_goal_before_decoding():
    rng = np.random.default_rng(1597)
    c = rng.normal(size=11)
    w = rng.normal(0.,.07,(5,2,2))
    clock = 29.
    before = w.copy()
    for role in ('both','position','speed','rotate'):
        out = model.transform(c,clock,w,role)
        u = (out[:5]-4*out[5:10])/(clock+out[10]-4.5)
        v = out[5:10]
        e = np.roll(w,2,axis=0) if role=='rotate' else w.copy()
        if role=='position':
            e[:,:,1] = 0.
        if role=='speed':
            e[:,:,0] = 0.
        pq,pv = model.response.delivered(u,v,out[:5],e)
        np.testing.assert_allclose(np.r_[pq,pv],c[:10])
        assert c[10]==out[10]
    np.testing.assert_array_equal(before,w)


def test_paired_contrast_drops_shared_faults_and_ignores_transfer_labels():
    rng = np.random.default_rng(97)
    def row(wins):
        return dict(f=rng.normal(size=6),wins=[wins]*3)
    practice = [row([False]*5) for _ in range(8)]
    test = [row([True]*5) for _ in range(4)]
    assert score.choices(practice,test)['paired']==[0]*4
    practice[0]['wins'][0][1] = True
    altered = deepcopy(test)
    for r in altered:
        r.pop('wins')
    assert score.choices(practice,test)==score.choices(practice,altered)
    assert score.choices(practice,test)['paired']==[1]*4


def test_measured_fit_and_held_out_native_results():
    data = archive.read(ROOT/'results.json')
    assert all(archive.digest(k)==v for k,v in data['pins'].items())
    trials = archive.read(ROOT/'trials.json.gz')
    assert all(archive.digest(k)==v for k,v in trials['pins'].items())
    samples = np.asarray(trials['samples'])
    np.testing.assert_allclose(model.response.fit(samples),trials['weights'])
    assert len(samples)==data['practice']
    rows = list(map(score.compact,trials['rows']))
    assert rows==data['rows'] and score.summarize(rows)==data['stats']['all']
    early = data['stats']['914']
    assert (data['transfer'] is not None)==(early['any_save']>=2 and early['any_stable']>=1)


def test_secondary_gap_data_and_inputs():
    result = archive.read(ROOT/'gap.json')
    assert all(archive.digest(k)==v for k,v in result['pins'].items())
    rows = archive.read(ROOT/'results.json')['rows']
    stats = result['stats']
    for name,group in stats.items():
        assert group['n']==sum(('legal' if r['wins'][0][0] else 'fault' if r['hit'][0] else 'miss')==name for r in rows)
        assert all(0<=n<=group['n'] for n in group['wide'])
    assert stats['miss']['wide'][0]==stats['miss']['n']
