from dataclasses import replace
import json
import gzip
import pytest
import numpy as np

from scripts.continual import descent_recheck as m


def test_features_exclude_present_size_and_labels():
    a = m.Observation(.02,.03,0.,11.,1.5,False)
    b = replace(a,stamp=.055,gap=9.)
    np.testing.assert_array_equal(m.features(a,b),m.features(a,replace(b,size=1.,paired=True)))
    assert m.features(a,replace(b,gap=None)) is None
    assert m.features(b,a) is None
    with pytest.raises(ValueError):
        m.Exposure([[a,b]])


def test_prior_half_is_the_only_source_of_the_later_prediction():
    data = json.loads(gzip.decompress((m.ROOT/'results.json.gz').read_bytes()))
    rows = [[m.Observation(**q) for q in group] for group in data['records']]
    estimated = m.sequence(rows[:4],rows[4:],'history')
    assert m.report(estimated)==data['stats']['later']['history']['early']
    assert [m.chances(group) for group in rows]==data['opportunities']
    assert [i+51 for i,g in enumerate(rows) if m.chances(g)]==[55,58]


def test_pairs_are_never_formed_between_attempts():
    a = dict(read=.01,stamp=.0,predicted=True,bad=True,size=1.6)
    assert m.report([[a],[a]])['pairs']==0
    assert m.report([[a,a]])['covered']==1
