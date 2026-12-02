from collections import Counter

from scripts.experimental.tt278_fresh_cell_transfer import PLAN, N, BANKS, checked
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_seal_is_independent_balanced_and_pinned_to_exact_banks():
    assert PLAN.is_file()
    p = checked()
    cards = p['assessment']
    ids = {c['id'] for c in cards}
    assert len(ids) == N
    assert len(p['candidate_ids_sorted']) == 150
    assert not ids.intersection(p['candidate_ids_sorted'])
    assert not ids.intersection(p['excluded_recorded_release_ids'])
    assert sorted(Counter(c['atlas_stratum'] for c in cards).values()) == [4,4,4,4]
    assert len({c[k] for c in cards for k in ('seed','reply_seed')}) == N*2
    assert all(p['inputs'][str(f)] == _hash(f) for f in BANKS.values())
    assert len(_read(BANKS['after'])['rows']) == 40
