import json

from scripts.experimental import tt1690_choice_trace as trace


def test_replay_and_omissions():
    data, pins = trace.load()
    s = trace.report(data)
    assert json.loads((trace.ROOT/'summary.json').read_text()) == dict(pins=pins, **s)
    assert [s[k]['total'] for k in ('online','frozen','wins_only','losses_only','reset')] == [30,26,28,29,28]
    changed = {r['index']:r for r in s['trace']}
    assert changed[37]['pivotal_wins'] == [34]
    assert changed[37]['pivotal_losses'] == [26]
    assert changed[40]['after_loss'] and changed[34]['after_change']
    assert changed[51]['pivotal_losses'] == [42,46]
    first = s['first_change']
    assert [first[k] for k in ('n','saved','lost','online','prior')] == [44,4,2,26,24]
    assert first['pivotal']['51'] == [dict(index=47, launch=4335, paid=False)]


def test_no_unchosen_or_current_credit():
    data, _ = trace.load()
    rows = data['rows']
    test = rows[97:]
    fit = trace.weights(rows)
    baseline = trace.replay(test, fit)
    for row, action in zip(test, baseline['actions'], strict=True):
        chosen = action+5 if action else 0
        row['legal'] = [v if j == chosen else not v for j,v in enumerate(row['legal'])]
    assert trace.replay(test, trace.weights(rows)) == baseline
    test[26]['legal'][0] = True
    changed = trace.replay(test, fit)
    assert changed['actions'][:27] == baseline['actions'][:27]
    assert changed['paid'][26] != baseline['paid'][26]
