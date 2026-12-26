import gzip
import json
import numpy as np

from scripts.continual import recent_motion as job


def test_silent_history_preserves_last_observed_response():
    def fake(p,e,x,m,learning):
        return np.zeros((len(m),2,5)),np.zeros((len(m),2,3))
    base = job.run.start(len(job.MODES))
    state = base.copy()+1.
    e = dict(r=dict(start=None))
    job.advance(fake,e,None,np.zeros((0,35)),state,base,False)
    for i,k in enumerate(job.MODES):
        np.testing.assert_array_equal(state[i],base[i]+float(k!='reset'))


def test_prior_exposure_cannot_change_the_first_drop():
    d = json.loads(gzip.decompress((job.ROOT/'results.json.gz').read_bytes()))
    for z in d['rows']:
        active = [e for e in z['events'] if e['start'] is not None]
        u = active[0]['tape']
        assert u[0]==u[1]==u[2]
        assert u[4]==u[5]==u[6]==u[7]
        if len(active)>1:
            v = active[1]['tape']
            assert v[0]==v[1] and v[4]==v[5]==v[6]
    for player in job.trial.PLAYERS:
        rows = [z for z in d['rows'] if z['player']==player]
        assert len(rows)==24
        assert job.comparison(rows)==d['stats'][player]['all']
