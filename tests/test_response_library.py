from pathlib import Path
import gzip
import json

import numpy as np

from scripts.continual import response_library as m


def modes():
    a = np.zeros((4,3,8))
    for i in range(4):
        a[i,:,i] = 1.
    return a


def test_known_step_lags_learn_after_observation():
    bank = m.Library(modes())
    bank.start()
    pre = bank.step(np.zeros(3),np.full(3,12.))
    np.testing.assert_array_equal(pre[0],np.full(3,3.))
    np.testing.assert_array_equal(pre[1],np.full(3,6.))
    bank.step(np.full(3,12.),None)
    assert np.min(bank.p[:,0])>.98
    bank.start()
    assert np.min(bank.p[:,0])>.7


def test_count_evidence_once_and_freeze():
    bank = m.Library(modes(),'fixed')
    bank.start()
    bank.step(np.zeros(3),np.ones(3))
    bank.step(np.ones(3),None)
    np.testing.assert_array_equal(bank.p,bank.uniform)


def test_prior_fit_depends_only_on_commands_and_observations():
    u = np.zeros((18,3))
    u[0] = 20.
    q = np.zeros((19,3))
    q[3:] = 20.
    w = m.acquire([(u,q)])
    assert np.array_equal(np.argmax(w,axis=1),[2]*3)
    assert np.min(w[:,2])>.99


def test_held_out_movements_and_learning():
    d = json.loads(gzip.decompress(Path('artifacts/cl1849_response_library/results.json.gz').read_bytes()))
    assert not set(d['training'])&set(d['held'])
    assert len(d['sim']['rows'])==18
    assert len(d['desk']['rows'])==18
    for k,part in [('sim','repeats'),('desk','later')]:
        v = d[k]['stats'][part]['two']['early']
        assert min(v['omit'][1],v['omit'][4])>0
    q = d['sim']['stats']['changed']['two']['early']['mean']
    assert q[0]>q[1]
