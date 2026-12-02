import pytest

from scripts.experimental import tt320_low_memory_interference as audit


@pytest.mark.parametrize(
    "append,evict,expected",
    [(True, True, "joint interaction required"),
     (True, False, "eviction sufficient, addition not sufficient"),
     (False, True, "addition sufficient, eviction not sufficient"),
     (False, False, "both separately sufficient")],
)
def test_two_by_two_keeps_independent_and_joint_mechanisms_separate(append, evict, expected):
    assert audit.classification(dict(before=True, after=False, append=append, evict=evict)) == expected
    with pytest.raises(ValueError):
        audit.classification(dict(before=True, after=True, append=append, evict=evict))


def test_committed_native_first_answers_and_no_retrieval_tie():
    d=audit._read(audit.RESULT)
    assert d['protocol_sha256']==audit._hash(audit.PLAN)
    cases={v['id']:v for v in d['cases']}
    assert set(cases)=={2985,3129}
    for i,c in cases.items():
        assert c['roles']['before']['reply'] and c['roles']['before']['paid']
        assert all(not c['roles'][mode]['hit'] and not c['roles'][mode]['reply'] for mode in ('after','evict'))
        assert bool(c['roles']['append']['reply'])==(i==3129)
        for role,w in c['comparison'].items():
            assert not any(w['any_reversed_insertion_order_changes_selected_retrieval'])
            assert w['first_signed_command_change']==(None if (i,role)==(3129,'append') else {2985:55,3129:70}[i])
        assert c['tapes']=={k:audit._hash(audit.ROOT/f'{i}-{k}.json.gz') for k in audit.ROLES}
    assert cases[3129]['comparison']['append']['same_entire_action_tape']
    assert cases[3129]['comparison']['append']['same_entire_native_event_tape']


def test_exact_candidate_ties_at_cutoff_not_just_equal_infinities():
    assert audit.cut_tie([.3,.6,.3],1)
    assert not audit.cut_tie([.3,.3,.6],2)
    assert not audit.cut_tie([.3,float('inf'),float('inf')],2)
