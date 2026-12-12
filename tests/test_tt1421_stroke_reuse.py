from dataclasses import replace
import json

from scripts.experimental import tt1420_stroke_pairs as pairs
from scripts.experimental import tt1421_stroke_reuse as run


def test_archive_pair_coverage_and_retention():
    practice, assessment, _ = pairs.load()
    assert len(practice) == 18 and len(assessment) == 16
    assert len({r.launch for r in assessment}) == 8
    assert {r.launch for r in practice}.isdisjoint(r.launch for r in assessment)
    assert sum(r.awards[0] for r in practice) == 4
    assert sum(r.awards[1] for r in practice) == 8
    assert sum(r.awards == (True, False) for r in practice) == 1
    gated = [r for r in assessment if pairs.eligible(r.onset)]
    assert len(gated) == 7 and all(r.leg in (1, 2) for r in gated)
    assert sum(r.awards == (False, True) for r in gated) == 2
    standard = [r for r in assessment if not pairs.eligible(r.onset)]
    assert len(standard) == 9 and sum(r.awards[0] for r in standard) == 8
    assert all(r.awards[1] is None for r in standard)
    for role, trace in run.seed_run(practice, assessment, 0)['assessment'].items():
        assert all(a['action'] == run.OLD for r, a in zip(assessment, trace, strict=True)
                   if not pairs.eligible(r.onset)), role


def test_unplayed_outcomes_are_invisible_through_both_phases():
    practice, assessment, _ = pairs.load()
    seed = 0
    trace = run.seed_run(practice, assessment, seed)

    def change_unplayed(rows, attempts):
        for row, attempt in zip(rows, attempts, strict=True):
            awards = list(row.awards)
            other = 1 - attempt['action']
            if awards[other] is not None:
                awards[other] = not awards[other]
            yield replace(row, awards=tuple(awards))

    new_practice = list(change_unplayed(practice, trace['practice']['online']))
    for role in ('seeded', 'cold', 'seeded_frozen'):
        new_assessment = list(change_unplayed(assessment, trace['assessment'][role]))
        changed = run.seed_run(new_practice, new_assessment, seed)
        assert changed['practice']['online'] == trace['practice']['online']
        assert changed['assessment'][role] == trace['assessment'][role]


def test_updates_follow_selected_awards_and_freezing_keeps_history():
    model = run.Selector()
    onset = (-.30, -.5, .9, 0., -5., 0.)
    assert model.choose(onset) == run.OLD
    model.observe(onset, run.OLD, False)
    assert model.choose(onset) == run.BLOCK
    history = model.lessons.copy()
    row = pairs.Pair('', 1, 0, 0, onset, (True, False))
    assert run.replay([row, row], model, 0, 0., learn=False) == [
        dict(action=run.BLOCK, award=False, explore=False),
        dict(action=run.BLOCK, award=False, explore=False),
    ]
    assert model.lessons == history
    run.replay([row], model, 0, 0., learn=True)
    assert model.lessons[-1] == (run.camera_key(onset), run.BLOCK, False)
    assert model.choose(onset) == run.OLD


def test_committed_report_reproduces():
    assert json.loads(json.dumps(run.report())) == json.loads(run.OUTPUT.read_text())
