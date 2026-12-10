from scripts.experimental import tt568_full_replay as R
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_alias_does_not_change_sealed_evaluation_or_report_bytes():
    original=_hash(R.exam.RESULT)
    raw=_read(R.exam.RESULT)
    adapted=R.witness_input(R.exam.RESULT)
    for row,source in zip(adapted['fresh']['rows'],raw['fresh']['rows'],strict=True):
        for role in row['roles']:
            assert row['roles'][role]['max_unbroken']==source['roles'][role]['max_single']
            assert 'max_unbroken' not in source['roles'][role]
    assert _hash(R.exam.RESULT)==original
    assert _hash(R.exam.PLAN)==adapted['protocol']
    assert len(R.exam.check()['deck']['assessment'])==24
