"""CL1508 verify the image convention and analysis separately from generation."""
from scripts.continual import release_learning_inward as run
from scripts.continual.release_learning_inward_score import matching, screen


def test_inward_approach_and_outward_return_are_independent_requirements():
    reference = dict(approach=-.5, drift_r=2., interval_ms=256., rise_r=3.)
    marks = {1: dict(reference), 2: dict(reference, approach=.01),
             3: dict(reference, drift_r=-1.), 4: None}
    a = matching({51: reference}, marks)
    assert a['n'] == 4 and a['valid'] == 3
    assert a['inward'] == 1 and a['links'] == {51: [1]}
    assert matching({51: reference}, {1: None})['neighbors'] == 0


def test_material_matched_subset_cannot_regress():
    prior = dict(inward=2, neighbors=2)
    improved = dict(inward=3, neighbors=3)
    data = {k: {m: dict(previous=prior, inward=improved) for m in run.base.MODES}
            for k in ('all', 'same_material')}
    assert screen(data, [])
    data['same_material']['frozen']['inward'] = dict(inward=2, neighbors=2)
    assert screen(data, [])
    data['same_material']['frozen']['inward']['neighbors'] = 1
    assert not screen(data, [])


def test_same_seeds_only_declared_lower_material_and_wait():
    before = run.base.ROOT
    with run.inward():
        assert run.base.ROOT != before
        assert run.base.OFFERS == (0, 1, 2, 8)
        for g in range(4):
            assert [run.base.level(g, j) for j in run.base.OFFERS] == [.62, .62, .62, None]
    assert run.base.ROOT == before


def test_nominal_handle_projects_to_left_of_blade():
    from scripts.continual.desk_cameras import Rig
    lens = Rig().table()
    # The renderer draws the grip on the negative y half-axis of the blade.
    handle, center, tip = lens.project([[0., -.1, 0.], [0., 0., 0.], [0., .07, 0.]])
    assert handle[0] < center[0] < tip[0]
