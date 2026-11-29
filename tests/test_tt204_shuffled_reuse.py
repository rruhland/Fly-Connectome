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
