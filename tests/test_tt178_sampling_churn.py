import numpy as np

from scripts.experimental import tt178_sampling_churn as t


def test_forwarding_rng_receipt_does_not_change_stock_values_or_state():
    a=np.random.default_rng(123)
    b=np.random.default_rng(123)
    tracked=t.GeneratorReceipt(b)
    assert tracked.uniform(.76,1.24)==a.uniform(.76,1.24)
    assert tracked.uniform(-2.2,2.2)==a.uniform(-2.2,2.2)
    np.testing.assert_array_equal(tracked.normal(size=10),a.normal(size=10))
    assert b.bit_generator.state==a.bit_generator.state
    assert [x[0] for x in tracked.draws]==['uniform','uniform','normal']


def test_schedule_comparison_requires_same_exact_parent_and_equal_multiplicity():
    a=dict(tick=12,selected=1,chosen_source='credited_sample',rng=dict(pre='same',calls={'normal':1}),
           candidates=[dict(kind='retrieval',sha256='p'),
             dict(kind='sample',sha256='child-a',parent=0,raw=[.1],draw_ordinals=[3])])
    b=dict(a,candidates=[a['candidates'][0],
             dict(kind='sample',sha256='child-b',parent=0,raw=[.3],draw_ordinals=[4])])
    z=t.compare(a,b)
    assert z['same_selected_sampling_parent']
    assert z['changed_packets_at_equal_count']==1
    assert z['offset_changes_at_equal_count']==1
    assert z['same_pre_rng']
    b['candidates'][0]=dict(kind='retrieval',sha256='new-parent')
    z=t.compare(a,b)
    assert z['stable_multiplicity']==0 and not z['same_selected_sampling_parent']
