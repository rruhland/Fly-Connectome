"""CL1659. Frozen decoder, prior allocation and complete retention audit."""
import json

from scripts.continual import curve_retention as run, curve_retention_score as score


def test_exclusions_are_whole_openings_with_alternating_panels():
    roster = run.assignments()
    assert len(set(roster))==len(roster)==42
    assert not set(roster).intersection(run.context.ASSIGN)
    assert [p for p,_ in roster]==[914,1102]*21
    for panel in run.context.PANELS:
        assert [i for p,i in roster if p==panel]==[
            i for i in range(24) if (panel,i) not in run.context.ASSIGN]


def test_registered_inputs():
    assert run.scoring.digest(run.ROOT/'PROTOCOL.md')==run.LOCK
    assert run.scoring.digest(run.curve.__file__)==run.FROZEN
    trial = score.pilot.read(score.TRIALS)
    replay_order = sorted(trial['rows'],key=lambda r:not r['changed'])
    assert [int(r['replayed']) for r in replay_order]==sorted(
        [int(r['replayed']) for r in replay_order],reverse=True)


def test_archived_opening_commands_and_legal_verdicts():
    r = score.report()
    assert r == json.loads((run.ROOT/'results.json').read_text())
    total = r['total']
    assert total['n']==42 and total['original']['legal']==40
    assert all(panel['n']==21 for panel in r['panels'].values())
    for key in ('original','coupled'):
        t = total[key]
        assert t['legal']<=t['hit']<=t['delivered']<=t['first']<=t['first_hit']<=42
    assert total['coupled']['legal']-40==len(total['gained'])-len(total['lost'])
    assert total['verified_changes']==len(total['gained'])+len(total['lost'])


def test_pooled_diagnostic_keeps_original_draw_once():
    data = json.loads((run.ROOT/'results.json').read_text())
    pooled = data['exploratory_original_draws']
    assert sum(p['original'] for p in pooled.values())==40
    pilot = json.loads((run.curve.ROOT/'results.json').read_text())
    extras = [r for r in pilot['rows'] if r['shift']==0]
    assert len(extras)==6 and not any(r['scores']['original']['legal'] for r in extras)
    assert sum(p['coupled'] for p in pooled.values()) == (
        data['total']['coupled']['legal']+sum(r['scores']['coupled']['legal'] for r in extras))
    for p in pooled.values():
        assert p['coupled']==p['shared']+len(p['gained'])
        assert p['original']==p['shared']+len(p['lost'])


def test_landings_plot_uses_original_draws_only():
    from xml.etree import ElementTree
    from scripts.continual.curve_retention_plot import plot
    data = json.loads((run.ROOT/'results.json').read_text())
    pilot = json.loads((run.curve.ROOT/'results.json').read_text())
    extras = [r for r in pilot['rows'] if r['shift']==0]
    svg = plot([('selected misses',extras), ('other openings',data['rows'])])
    assert svg == (run.ROOT/'landings.svg').read_text()
    root = ElementTree.fromstring(svg)
    assert len(root.findall('.//{http://www.w3.org/2000/svg}circle'))==2*48+6
