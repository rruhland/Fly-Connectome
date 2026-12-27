from copy import deepcopy
import gzip
import json

import numpy as np

from scripts.continual import candidate_match_score as testbed
from scripts.continual import candidate_match as model


def test_no_hidden_side_or_future_update():
    trial = testbed.ref.load(testbed.PANELS['carry']/'carry-0.json.gz')[0]
    data,faces = testbed.public(trial)
    index = next(i for i,r in enumerate(data) if i>14 and not data[i-1][2] and r[2])
    rng = np.random.default_rng(1)
    both,side = model.practice([(data[:index-1],faces)],rng)
    model_a = model.Session(both,side,np.random.default_rng(2))
    model_b = deepcopy(model_a)
    challenge = {index:np.array(testbed.ref.SHIFTS)}
    altered = list(data[:index+1])
    t,now,_,w,enc = altered[index-1]
    altered[index-1] = t,now,[1.e5,1.e5,8.],w,enc
    a = model_a.offer(data,faces,challenge)
    b = model_b.offer(altered,faces[:index+1],challenge)
    assert index in a and a==b


def test_jitter_distinct_from_grade():
    shifts = model.jitter(np.random.default_rng(2))
    assert not shifts[0].any()
    radii = np.linalg.norm(shifts[1:],axis=1)
    assert np.all((radii>.5)&(radii<2.5))
    assert np.all(shifts[1:]!=0.)


def test_reproduce_every_score_and_learning_reset():
    data = json.loads(gzip.decompress((testbed.ROOT/'results.json.gz').read_bytes()))
    records = testbed.study([])
    assert records==data['rows'] and testbed.score(records)==data['stats']
    for item in records:
        fit = item['forecast']['learned']
        assert fit['carry']>=fit['reset']>=fit['frozen']
        if not item['offer']:
            assert fit['reset']==fit['carry']
