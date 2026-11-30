import numpy as np

from scripts.experimental import tt239_streaming_coreset as bank
from scripts.experimental.tt4_transfer_trial import _read, _hash


def row(x, motor=0.):
    k=np.zeros(16)
    k[0]=x
    g=np.zeros((21,6))
    g[:,0]=motor
    return k,g,('live',1,int(x*10))


def test_cohort_is_not_protected_and_redundant_new_rows_do_not_flush_old():
    trial=bank.CoverageBank([row(0.),row(.1),row(2.)])
    assert trial.offer(row(.05),3) is None
    assert trial.offer(row(3.),4)==0
    assert trial.indices().tolist()==[1,2,4]
    assert trial.offer(row(.1,.6),5)==2
    assert trial.indices().tolist()==[1,4,5]


def test_control_and_factual_outcome_are_bound_to_sealed_stream():
    q=_read(bank.ROOT/'built.json')
    assert q['stream']==_hash(bank.STREAM)
    assert q['stats']['coreset']['learned_by_age']==q['stats']['age_match']['learned_by_age']==[256,169,109,75,159]
    assert all(len(v['allowed_indices'])==768 for v in q['stats'].values())
    a=q['held_factual']
    assert np.asarray([v['returns'] for v in a]).sum(axis=0).tolist()==[158,88]
    assert sum(len(v['shared']) for v in a)==18
    assert all(z['legal'][0]==z['legal'][1] for v in a for z in v['shared'])
