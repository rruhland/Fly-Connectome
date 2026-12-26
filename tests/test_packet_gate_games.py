from types import SimpleNamespace

import numpy as np

from scripts.continual import packet_gate_games as study
from scripts.continual.packet_gate_games import ROOT,gate,fresh,digest,source


def test_direct_actor_matches_the_actual_old_motor_on_eligible_records():
    """A fresh panel can contain no eligible shot. Verify the branch separately."""
    records = fresh._read(gate.ROOT/'results.json')['rows']
    routes = {(r['panel'],r['game'],r['leg']):r['routes'][gate.MODES.index('frozen')] for r in records}
    tests = fresh._read(gate.cal.ROOT/'trials.json.gz')
    panels = {k:fresh._read(source.archive.DATA/source.PANELS[k])['games'] for k in (488,523,1558)}
    keys,values = [a[::16] for a in fresh.base.fit.load(set())[1:]]
    model = study.practice()
    selected = []
    for trial in tests['rows']:
        panel,i,j = trial['panel'],trial['game'],trial['leg']
        if panel not in panels:
            continue
        game = panels[panel][i]
        obs = [o for p in game['points'] for o in p['obs']]
        r = game['requests'][j]
        tick = r['tick']
        v = r['revision']
        actor = object.__new__(study.Player)
        actor.f = np.asarray(r['choice']['f'])
        actor.key = np.r_[actor.f,r['choice']['key']]
        actor.model = model
        actor.mode = 'online'
        actor.keys,actor.values = keys,values
        actor.commands = fresh.job.revise.motor.recall(keys,values,actor.key,'small')
        actor.track = [row[1] for row in obs[tick:tick+4]]
        actor.gain = SimpleNamespace(read=lambda:v['gain'])
        actor.entry = dict(length=v['length'],gain=v['gain'],changed=False)
        cmd = actor.command(*obs[tick+4][1:])
        route = routes[panel,i,j]
        selected.append(route=='raw')
        assert actor.entry['check']['selected']==selected[-1]
        k = tests['roles'].index(route)
        n = trial['steps'][k]
        np.testing.assert_array_equal(cmd,trial['rates'][k][4])
        np.testing.assert_array_equal(actor.commands[:n],trial['rates'][k][:n])
    assert len(selected)==18 and sum(selected)==6


def test_complete_pairs_and_first_actions():
    data = fresh._read(ROOT/'results.json')
    assert all(digest(k)==v for k,v in data['pins'].items())
    rows = data['contrast']['rows']
    assert len(rows)==study.assignment.N==8
    for i,role in enumerate(study.ROLES):
        live = fresh._read(ROOT/role/f'live-{i}.json.gz')
        replay = fresh._read(ROOT/role/f'replay-{i}.json')
        for d in live,replay:
            assert all(digest(k)==v for k,v in d['pins'].items())
        assert [g['returns'] for g in live['games']]==[r[role] for r in rows]
        assert len(replay['proofs'])==8
    assert not data['checks']
    assert all('leg' not in r and r['delta']==0 for r in rows)
