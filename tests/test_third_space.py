import json
from scripts.continual import third_space as trial


def test_regrade_changed_prior_collision():
    hit = dict(speed=.15,rise=.05,radius=.001)
    weak = dict(hit,rise=.044)
    assert not trial.measure([weak,weak,hit])['pair']
    assert not trial.measure([weak,hit,weak])['pair']
    assert trial.measure([weak,hit,hit])['pair']
    assert not trial.measure([weak,hit,hit])['fourth']


def test_two_observable_prefixes():
    for group in range(4):
        for row in trial.sim.play.read(trial.trial.path(group)):
            if row['role']!='early' or row['level'] is None:
                continue
            cuts = trial.cuts_for(row)
            if not trial.measure(row['contacts'])['second']:
                assert not cuts
                continue
            assert cuts['early']<cuts['late']
            a,b = [row['trace'][cuts[k]] for k in ('early','late')]
            assert a['effect']['cue'] is None and a['readout']['h']<=2
            assert b['effect']['cue'] and a['obs']['allowed'] and b['obs']['allowed']


def test_replay_has_no_hidden_selection():
    d = json.loads((trial.ROOT/'results.json').read_text())
    assert d['offers']==32 and d['seconds']==11 and d['pairs']==1
    assert trial.grade(d['rows'])=={k:d[k] for k in trial.grade(d['rows'])}
    for k in ('early','late'):
        assert d[k]['n']==11
        for r in d['rows']:
            if r['choices']:
                assert set(r['choices'][k]['alternatives'])==set(trial.patterns())
