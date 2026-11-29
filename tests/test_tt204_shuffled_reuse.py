from scripts.experimental.tt204_confirmed_reuse_outcomes import Shuffled


def test_control_preserves_exposure_and_marginals_across_restore():
    items = [dict(query=[i], motion=str(i), paid=(i%4 != 0)) for i in range(70)]
    table = Shuffled(items)
    view = table.labeled_history()
    assert [x[0] for x in view] == [x["motion"] for x in items]
    assert sum(x[2] for x in view) == sum(x["paid"] for x in items)
    assert any(x[2] != y["paid"] for x,y in zip(view,items))
    table.add(dict(query=[70], motion="70", paid=False))
    assert table.labeled_history() == Shuffled(items+[dict(query=[70], motion="70", paid=False)]).labeled_history()


def test_existing_assessments_stay_release_disjoint_and_revisits_require_two_new_streams():
    import pytest
    from scripts.experimental.tt42_learning_course import check_carried_releases
    old = [dict(id=3, seed=37, reply_seed=92)]
    fresh = [dict(id=3, seed=101, reply_seed=202)]
    with pytest.raises(ValueError, match="overlap"):
        check_carried_releases(old, fresh)
    check_carried_releases(old, fresh, fresh_practice_draws=True)
    for key in ("seed", "reply_seed"):
        with pytest.raises(ValueError, match="repeats"):
            check_carried_releases(old, [{**fresh[0], key:old[0][key]}], fresh_practice_draws=True)
